// heat_solver.cpp
// deal.II Q1 FEM heat conduction with SIMP conductivity.  Forward-only
// reference implementation; the Python tesseract is forward-only and never
// requests the gradient.
//
// Usage:
//   heat_solver <input.json>
//   mpirun -n P heat_solver --serve
//
// The mesh is a parallel::shared::Triangulation, so every process holds all
// cells and assembles the ones it owns.
//
// Inputs (read from input.json):
//   nx, ny, nz         : structured hex grid counts
//   Lx, Ly, Lz         : domain extents
//   k_max, p_exp       : SIMP parameters
//   rho_file           : path to rho.npy  (float32, length nx*ny*nz)
//   dirichlet_mask     : per-node group index (0=free, k>=1 → group k)
//   dirichlet_values   : [[T_group1], [T_group2], ...]
//   neumann_mask       : per-node Neumann group (0=none, k>=1 → group k)
//   neumann_values     : [[q_group1], [q_group2], ...]
//
// Outputs (written to the directory containing input.json):
//   temperature.npy    : float32 array, length n_nodes, ordered (iz,iy,ix)
//   compliance.txt     : single scalar C

#include <deal.II/base/index_set.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/distributed/shared_tria.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/vector.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/base/mpi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if __has_include(<nlohmann/json.hpp>)
#  include <nlohmann/json.hpp>
   using json = nlohmann::json;
#else
#  error "nlohmann/json.hpp not found. Install libnlohmann-json-dev."
#endif

#include "cnpy.h"

using namespace dealii;

// ---------------------------------------------------------------------------
// Python node index: iz*(nx+1)*(ny+1) + iy*(nx+1) + ix
// Python cell index: iz*nx*ny + iy*nx + ix
// Matches _hex_mesh_arrays in benchmarks/problems/thermal_mesh.py
// ---------------------------------------------------------------------------
static inline int node_idx(int ix, int iy, int iz, int nx, int ny) {
    return iz * (nx + 1) * (ny + 1) + iy * (nx + 1) + ix;
}
static inline int cell_idx(int ix, int iy, int iz, int nx, int ny) {
    return iz * nx * ny + iy * nx + ix;
}

// ---------------------------------------------------------------------------
// Load a float32 .npy array → vector<double>
// ---------------------------------------------------------------------------
static std::vector<double> load_npy_f32(const std::string& path) {
    cnpy::NpyArray arr = cnpy::npy_load(path);
    const float* p = arr.data<float>();
    return std::vector<double>(p, p + arr.num_vals);
}

// Kept for backward-compat (load_rho was the original name)
static inline std::vector<double> load_rho(const std::string& path) {
    return load_npy_f32(path);
}

// ---------------------------------------------------------------------------
// Convert a face vertex coordinate to its Python node index
// ---------------------------------------------------------------------------
static int coord_to_py_node(const Point<3>& vp, double dx, double dy, double dz,
                             int nx, int ny) {
    int ix = static_cast<int>(std::round(vp[0] / dx));
    int iy = static_cast<int>(std::round(vp[1] / dy));
    int iz = static_cast<int>(std::round(vp[2] / dz));
    return node_idx(ix, iy, iz, nx, ny);
}

// ---------------------------------------------------------------------------
// Get the Neumann group of a boundary face, or 0 if none.
// A face belongs to group k > 0 iff ALL 4 corner vertices have n_mask == k.
// ---------------------------------------------------------------------------
static int face_neumann_group(
    const DoFHandler<3>::active_cell_iterator& cell,
    unsigned int face_no,
    double dx, double dy, double dz,
    int nx, int ny,
    const std::vector<int>& mask)
{
    if (mask.empty()) return 0;
    int g0 = -1;
    // A 3-D hex face has 4 vertices (GeometryInfo<3>::vertices_per_face == 4).
    // We access them via cell->face(face_no)->vertex(v).
    const auto face = cell->face(face_no);
    for (unsigned int v = 0; v < face->n_vertices(); ++v) {
        int py = coord_to_py_node(face->vertex(v), dx, dy, dz, nx, ny);
        if (py < 0 || py >= static_cast<int>(mask.size())) return 0;
        int g = mask[py];
        if (v == 0) g0 = g;
        else if (g != g0) return 0;
    }
    return (g0 > 0) ? g0 : 0;
}

// ---------------------------------------------------------------------------
// Main solver routine
// ---------------------------------------------------------------------------
static void run(const std::string& input_path) {


    // ---- Parse JSON ---------------------------------------------------------
    std::ifstream fin(input_path);
    if (!fin.is_open())
        throw std::runtime_error("Cannot open input file: " + input_path);
    json j;
    fin >> j;

    const int    nx    = j["nx"].get<int>();
    const int    ny    = j["ny"].get<int>();
    const int    nz    = j["nz"].get<int>();
    const double Lx    = j["Lx"].get<double>();
    const double Ly    = j["Ly"].get<double>();
    const double Lz    = j["Lz"].get<double>();
    const double k_max = j["k_max"].get<double>();
    const double p_exp = j["p_exp"].get<double>();
    const double k_min = 1e-3 * k_max;

    const double dx = Lx / nx;
    const double dy = Ly / ny;
    const double dz = Lz / nz;

    std::filesystem::path wd = std::filesystem::path(input_path).parent_path();

    // ---- Load density field -------------------------------------------------
    const std::string rho_path = (wd / j["rho_file"].get<std::string>()).string();
    std::vector<double> rho = load_rho(rho_path);
    const int n_cells_total = nx * ny * nz;
    if (static_cast<int>(rho.size()) < n_cells_total)
        throw std::runtime_error("rho array shorter than expected n_cells");

    // ---- Load volumetric heat source (optional) --------------------------------
    // source[e] is the per-cell heat source (W/m³). If "source_file" is absent or
    // empty, source defaults to zero (pure Neumann / Dirichlet problem).
    std::vector<double> source_field(n_cells_total, 0.0);
    if (j.contains("source_file") && !j["source_file"].get<std::string>().empty()) {
        const std::string src_path = (wd / j["source_file"].get<std::string>()).string();
        std::vector<double> src_raw = load_npy_f32(src_path);
        for (int i = 0; i < n_cells_total && i < static_cast<int>(src_raw.size()); ++i)
            source_field[i] = src_raw[i];
    }
    const double vol_e = dx * dy * dz;   // element volume (uniform mesh)

    // ---- Parse BCs ----------------------------------------------------------
    const std::vector<int> d_mask =
        j["dirichlet_mask"].get<std::vector<int>>();
    const std::vector<std::vector<double>> d_values =
        j["dirichlet_values"].get<std::vector<std::vector<double>>>();

    const std::vector<int> n_mask =
        j["neumann_mask"].get<std::vector<int>>();
    const std::vector<std::vector<double>> n_values =
        j["neumann_values"].get<std::vector<std::vector<double>>>();


    // ---- Build deal.II mesh -------------------------------------------------
    const MPI_Comm comm = MPI_COMM_WORLD;
    // Every process builds the whole mesh. Z-order partitioning is cheap,
    // while METIS made building the mesh at nx = 512 three times slower on
    // four processes than on one.
    parallel::shared::Triangulation<3> tria(
        comm, Triangulation<3>::none, false,
        parallel::shared::Triangulation<3>::partition_zorder);
    GridGenerator::subdivided_hyper_rectangle(
        tria,
        {static_cast<unsigned int>(nx),
         static_cast<unsigned int>(ny),
         static_cast<unsigned int>(nz)},
        Point<3>(0.0, 0.0, 0.0),
        Point<3>(Lx, Ly, Lz));

    // ---- DoFHandler (Q1 = trilinear hex) ------------------------------------
    FE_Q<3> fe(1);
    DoFHandler<3> dof_handler(tria);
    dof_handler.distribute_dofs(fe);
    const unsigned int n_dofs = dof_handler.n_dofs();
    const IndexSet locally_owned = dof_handler.locally_owned_dofs();
    const IndexSet locally_relevant =
        DoFTools::extract_locally_relevant_dofs(dof_handler);

    // ---- Map deal.II DOF index → Python node index --------------------------
    // Every process holds all cells, so the vertices of all cells give the
    // Python node of every DOF.
    std::vector<int> dof_to_py(n_dofs);
    for (const auto& cell : dof_handler.active_cell_iterators()) {
        for (unsigned int v = 0; v < cell->n_vertices(); ++v) {
            dof_to_py[cell->vertex_dof_index(v, 0)] =
                coord_to_py_node(cell->vertex(v), dx, dy, dz, nx, ny);
        }
    }

    // Inverse map: Python node → deal.II DOF index (Q1: 1-to-1)
    std::vector<int> py_to_dof(n_dofs, -1);
    for (unsigned int d = 0; d < n_dofs; ++d) {
        int py = dof_to_py[d];
        if (py >= 0 && py < static_cast<int>(n_dofs))
            py_to_dof[py] = static_cast<int>(d);
    }

    // ---- Dirichlet BCs as constraints, which the assembly applies -----------
    AffineConstraints<double> constraints(locally_owned, locally_relevant);
    for (int py_node = 0; py_node < static_cast<int>(d_mask.size()); ++py_node) {
        int grp = d_mask[py_node];
        if (grp <= 0 || grp > static_cast<int>(d_values.size())) continue;
        int dof = py_to_dof[py_node];
        if (dof >= 0 && locally_relevant.is_element(dof)) {
            constraints.add_line(dof);
            constraints.set_inhomogeneity(dof, d_values[grp - 1][0]);
        }
    }
    constraints.close();

    // ---- Sparsity / system objects ------------------------------------------
    DynamicSparsityPattern dsp(locally_relevant);
    DoFTools::make_sparsity_pattern(dof_handler, dsp, constraints, false);
    SparsityTools::distribute_sparsity_pattern(
        dsp, locally_owned, comm, locally_relevant);

    TrilinosWrappers::SparseMatrix system_matrix;
    system_matrix.reinit(locally_owned, locally_owned, dsp, comm);
    TrilinosWrappers::MPI::Vector system_rhs(locally_owned, comm);
    TrilinosWrappers::MPI::Vector solution(locally_owned, comm);

    // ---- Quadrature ---------------------------------------------------------
    const QGauss<3> q_vol(2);
    const QGauss<2> q_face(2);

    FEValues<3>     fev(fe, q_vol,  update_gradients | update_JxW_values);
    FEFaceValues<3> fefv(fe, q_face, update_values | update_JxW_values);

    const unsigned int dpc   = fe.n_dofs_per_cell();
    const unsigned int nq    = q_vol.size();
    const unsigned int nfq   = q_face.size();

    FullMatrix<double>                      cell_mat(dpc, dpc);
    Vector<double>                          cell_rhs_vec(dpc);
    std::vector<types::global_dof_index>    local_dof_idx(dpc);


    // ---- Assembly -----------------------------------------------------------
    for (const auto& cell : dof_handler.active_cell_iterators()) {
        if (!cell->is_locally_owned()) continue;
        fev.reinit(cell);
        cell_mat     = 0.0;
        cell_rhs_vec = 0.0;

        // Python cell index via centroid
        const auto ctr = cell->center();
        int cix = std::max(0, std::min(static_cast<int>(std::floor(ctr[0] / dx)), nx - 1));
        int ciy = std::max(0, std::min(static_cast<int>(std::floor(ctr[1] / dy)), ny - 1));
        int ciz = std::max(0, std::min(static_cast<int>(std::floor(ctr[2] / dz)), nz - 1));
        int py_c = cell_idx(cix, ciy, ciz, nx, ny);

        double rho_e = std::max(0.0, std::min(1.0, rho[py_c]));
        double k_e   = k_min + (k_max - k_min) * std::pow(rho_e, p_exp);

        // Stiffness matrix
        for (unsigned int q = 0; q < nq; ++q)
            for (unsigned int i = 0; i < dpc; ++i)
                for (unsigned int j = 0; j < dpc; ++j)
                    cell_mat(i, j) += k_e *
                                      fev.shape_grad(i, q) *
                                      fev.shape_grad(j, q) *
                                      fev.JxW(q);

        // Neumann flux on boundary faces
        for (unsigned int face_no = 0; face_no < cell->n_faces(); ++face_no) {
            if (!cell->at_boundary(face_no)) continue;
            int grp = face_neumann_group(cell, face_no, dx, dy, dz, nx, ny, n_mask);
            if (grp <= 0 || grp > static_cast<int>(n_values.size())) continue;

            double q_n = n_values[grp - 1][0];
            fefv.reinit(cell, face_no);
            for (unsigned int fq = 0; fq < nfq; ++fq)
                for (unsigned int i = 0; i < dpc; ++i)
                    cell_rhs_vec(i) += q_n * fefv.shape_value(i, fq) * fefv.JxW(fq);
        }

        // Volumetric heat source: lumped equal distribution to all cell nodes
        // f_i += source_e * vol_e / dpc   (matches Python warp_thermal / adjoint)
        {
            double src_contrib = source_field[py_c] * vol_e / static_cast<double>(dpc);
            for (unsigned int i = 0; i < dpc; ++i)
                cell_rhs_vec(i) += src_contrib;
        }

        cell->get_dof_indices(local_dof_idx);
        constraints.distribute_local_to_global(
            cell_mat, cell_rhs_vec, local_dof_idx, system_matrix, system_rhs);
    }
    system_matrix.compress(VectorOperation::add);
    system_rhs.compress(VectorOperation::add);


    // ---- Solve CG -----------------------------------------------------------
    // Algebraic multigrid (Trilinos ML) instead of SSOR: the forward checks are
    // unchanged, and the solve is faster from nx = 256 on (2.4x at nx = 1024).
    TrilinosWrappers::PreconditionAMG precond;
    TrilinosWrappers::PreconditionAMG::AdditionalData amg_data;
    amg_data.elliptic = true;
    precond.initialize(system_matrix, amg_data);
    SolverControl solver_control(50000, 1e-8 * system_rhs.l2_norm());
    SolverCG<TrilinosWrappers::MPI::Vector> cg(solver_control);
    cg.solve(system_matrix, solution, system_rhs, precond);
    constraints.distribute(solution);

    // Every process gets the whole solution.
    const Vector<double> full_solution(solution);

    // ---- Compliance  C = ∮_Γ_N q_n · T dΓ ---------------------------------
    double compliance = 0.0;
    for (const auto& cell : dof_handler.active_cell_iterators()) {
        if (!cell->is_locally_owned()) continue;
        for (unsigned int face_no = 0; face_no < cell->n_faces(); ++face_no) {
            if (!cell->at_boundary(face_no)) continue;
            int grp = face_neumann_group(cell, face_no, dx, dy, dz, nx, ny, n_mask);
            if (grp <= 0 || grp > static_cast<int>(n_values.size())) continue;

            double q_n = n_values[grp - 1][0];
            fefv.reinit(cell, face_no);
            cell->get_dof_indices(local_dof_idx);

            for (unsigned int fq = 0; fq < nfq; ++fq) {
                double T_q = 0.0;
                for (unsigned int i = 0; i < dpc; ++i)
                    T_q += full_solution(local_dof_idx[i]) * fefv.shape_value(i, fq);
                compliance += q_n * T_q * fefv.JxW(fq);
            }
        }
    }
    compliance = Utilities::MPI::sum(compliance, comm);
    if (Utilities::MPI::this_mpi_process(comm) != 0) return;


    // ---- Write temperature.npy (Python node order) -------------------------
    std::vector<float> temp_py(n_dofs, 0.0f);
    for (unsigned int d = 0; d < n_dofs; ++d) {
        int py = dof_to_py[d];
        if (py >= 0 && py < static_cast<int>(n_dofs))
            temp_py[py] = static_cast<float>(full_solution(d));
    }
    cnpy::npy_save((wd / "temperature.npy").string(), temp_py.data(),
                   {static_cast<size_t>(n_dofs)});

    // ---- Write compliance.txt ----------------------------------------------
    {
        std::ofstream fout((wd / "compliance.txt").string());
        fout << std::setprecision(16) << compliance << "\n";
    }

}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

// Blocks until rank 0 enters the same call. Ranks that wait for the next
// request poll and sleep, since blocking MPI calls busy-wait.
static void wait_for_rank_0(MPI_Comm comm) {
    MPI_Request request;
    MPI_Ibarrier(comm, &request);
    if (Utilities::MPI::this_mpi_process(comm) == 0) {
        MPI_Wait(&request, MPI_STATUS_IGNORE);
        return;
    }
    int done = 0;
    while (!done) {
        MPI_Test(&request, &done, MPI_STATUS_IGNORE);
        if (!done) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// With --serve, rank 0 reads one input.json path per line from stdin and
// answers each with a line "ok" or "error: <message>" on stdout, so one set of
// processes serves every request of a tesseract. With several processes, an
// error ends them all, since the others may be waiting in a collective call.
int main(int argc, char* argv[]) {
    // invalid_unsigned_int splits the cores among the processes on the machine.
    Utilities::MPI::MPI_InitFinalize mpi(argc, argv, numbers::invalid_unsigned_int);
    const MPI_Comm comm = MPI_COMM_WORLD;
    const bool root = Utilities::MPI::this_mpi_process(comm) == 0;
    if (argc < 2) {
        std::cerr << "Usage: heat_solver <input.json> | --serve\n";
        return 1;
    }
    if (std::string(argv[1]) == "--serve") {
        while (true) {
            std::string path;
            bool have_request = false;
            if (root) have_request = static_cast<bool>(std::getline(std::cin, path));
            wait_for_rank_0(comm);
            have_request = Utilities::MPI::broadcast(comm, have_request, 0);
            if (!have_request) break;
            path = Utilities::MPI::broadcast(comm, path, 0);
            try {
                run(path);
                if (root) std::cout << "ok" << std::endl;
            } catch (const std::exception& e) {
                std::string msg = e.what();
                std::replace(msg.begin(), msg.end(), '\n', ' ');
                if (root) std::cout << "error: " << msg << std::endl;
                else std::cerr << "error: " << msg << std::endl;
                if (Utilities::MPI::n_mpi_processes(comm) > 1) MPI_Abort(comm, 1);
            }
        }
        return 0;
    }
    const std::string input_path = argv[1];

    try {
        run(input_path);
    } catch (const std::exception& e) {
        std::cerr << "heat_solver error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
