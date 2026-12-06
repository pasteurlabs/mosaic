/* Experiment settings shown in the "Setup" blocks of the viewer. Hand-written from the benchmark source and the
   paper appendix at the paper's tag (config.py, physics.py and optimization.py of each problem under mosaic/benchmarks/problems,
   shared/gradient.py, cost.py and optimization.py there, and paper/appendix.tex); the numbers are those in each experiment's
   params.json in the A100 results archive. */
const HW = 'One Azure NC24ads A100 v4 instance: NVIDIA A100 80 GB, 24 cores of an AMD EPYC 7V13, 216 GiB RAM. CPU-only solvers run on the same machine.';
const LBFGS = 'SciPy L-BFGS-B, memory 10, no bounds. Stops at the iteration limit, at a gradient norm below 10⁻⁷, or when the line search fails.';
const FD_METHOD = [
  ['Loss', 'J = sum of the squared solver output, differentiated with respect to the input field through the solver’s vector–Jacobian product.'],
  ['Comparison', 'Central finite difference along random unit directions d: [J(x + εs·d) − J(x − εs·d)] / (2εs), with s the RMS of the input.'],
  ['Error', '|FD − ⟨g, d⟩| / max(|FD|, |⟨g, d⟩|) per direction; the figure shows the mean over directions. Cosine: between the vectors of finite-difference and gradient values over all directions.'],
];
window.SETUP = {
  exact: { title: 'exact gradient check', rows: [
    ['Flow', 'Taylor–Green vortex on a 32² grid, 20 steps of Δt = 0.05, for ν = 0.001, 0.005, 0.01, 0.02, 0.05.'],
    ['Reference', 'The gradient of the loss follows in closed form from the exact solution u(0)·e^(−2νt).'],
    ['Error', 'Relative ℓ₂ difference between the solver’s gradient and the exact one, for the gradient with respect to the initial state and with respect to ν.'],
  ] },
  kolmogorov: { title: 'forced turbulence', rows: [
    ['Flow', 'Doubly periodic 2D Kolmogorov flow: sinusoidal body force at wavenumber 4 with amplitude 1, linear drag 0.1, ν = 0.002.'],
    ['Grids', 'N² with N = 32, 64, 128, 256.'],
    ['Reference', 'A 1024² run of the same flow from the same initial state.'],
    ['Error', 'Relative ℓ₂ difference to the reference at t = 1; the median over three initial states.'],
  ] },
  tgv: { title: 'Taylor–Green vortex', rows: [
    ['Domain', 'Doubly periodic square [0, 2π]², incompressible flow with a pressure projection each step.'],
    ['Initial state', 'u = sin x cos y, v = −cos x sin y.'],
    ['Parameters', 'ν = 0.05, grid N² with N = 16, 32, 64, 128. Time step scaled with the grid, Δt = 0.01·128/N, to the same end time t = 1.28.'],
    ['Error', 'Relative ℓ₂ difference to the exact solution u(0)·e^(−2νt) at the end time, over all grid points and both velocity components.'],
  ] },
  cylinder: { title: 'cylinder benchmark', rows: [
    ['Geometry', 'Channel [0, 2.2] × [0, 0.41], cylinder of diameter D = 0.1 centred at (0.2, 0.2) (Schäfer and Turek 1996, test 2D-1).'],
    ['Boundaries', 'Inlet: parabola u(y) = 4·U<sub>m</sub>·y(H − y)/H² with U<sub>m</sub> = 0.3, mean speed 0.2. Outlet: zero normal gradient, p = 0. No-slip on the channel walls and the cylinder.'],
    ['Flow', 'ν = 10⁻³, ρ = 1, Re = 20 (steady). Simulated to t = 8.'],
    ['Grid', 'Uniform, 10 or 20 cells per diameter: 220 × 41 or 440 × 82 cells.'],
    ['Cylinder', 'OpenFOAM and PICT: body-fitted O-grids. PhiFlow, Warp-NS and XLB: a shared staircase mask. INS.jl: Brinkman penalization on the same mask.'],
    ['Drag', 'C<sub>D</sub> = 2F<sub>x</sub>/(Ū²D) from each solver’s force on the cylinder, averaged over the last 20% of the run. Δp = p(0.15, 0.2) − p(0.25, 0.2).'],
    ['Score', '|C<sub>D</sub> − 5.5795| / 5.5795 at 20 cells per diameter.'],
  ] },
  cost_F3: { title: '3D flow timing', rows: [
    ['Problem', 'Triply periodic cube [0, 2π]³, Taylor–Green initial state, ν = 0.01, Δt = 0.01, 50 steps, N³ cells with N = 16 to 128.'],
    ['Forward', 'One forward solve. One untimed warm-up call absorbs compilation, then 3 timed calls; the figure shows the median.'],
    ['Gradient', 'One vector–Jacobian product of the final state with respect to the initial velocity. Every solver recomputes the forward pass inside it, so it is forward plus adjoint.'],
    ['Timed window', 'Includes serialization and the HTTP round trip to the solver’s container; excludes container start-up. A solver’s sweep stops at the first out-of-memory, timeout or trial over 1,000 s.'],
    ['Hardware', HW],
  ] },
  cost_S: { title: 'structural timing', rows: [
    ['Problem', 'Linear elasticity on a 2 × 1 × 1 beam, clamped at x = 0, uniform load over the face x = 2. Uniform density 0.5.'],
    ['Mesh', 'nx × 2 × nx/2 hexahedral elements, nx = 4 to 128.'],
    ['Forward', 'One linear solve returning the compliance. One untimed warm-up call, then 10 timed calls; the figure shows the median.'],
    ['Gradient', 'One vector–Jacobian product of the compliance with respect to the element densities, forward solve included.'],
    ['Hardware', HW],
  ] },
  loc: { title: 'how lines are counted', rows: [
    ['Scope', 'Code written for the wrapper that puts a solver behind the shared interface, not the solver itself. Schemas, interface entry points and imports are not counted.'],
    ['Numerics', 'Physics and utility code of the wrapper.'],
    ['Gradient', 'Lines tagged as gradient code. The paper’s table counts them within the numerics column.'],
    ['Setup, I/O', 'Initialization code, and conversion of inputs and outputs.'],
  ] },
  fd: { title: 'finite-difference check', rows: FD_METHOD },
  fd_H: { title: 'H problem', rows: [['Problem', 'Heat conduction on a 8 × 4 × 1 mesh, random density (seed 0), total heat input 1. Loss: squared thermal compliance.'], ['Sweep', 'ε from 1 to 10⁻⁴, 6 directions.']] },
  fd_S: { title: 'S problem', rows: [['Problem', 'Elasticity on a 8 × 2 × 4 mesh, random density (seed 0), corner load, total force 1. Loss: squared compliance.'], ['Sweep', 'ε from 2 to 10⁻⁴, 6 directions.']] },
  fd_F2: { title: 'F2 problem', rows: [['Problem', 'Periodic 2D flow, 16² grid, random multi-mode initial state (seed 42, peak speed 0.3), ν = 0.001, Δt = 0.05, 20 steps. Gradient with respect to the initial velocity.'], ['Sweep', 'ε from 5 to 10⁻⁴, 20 directions.']] },
  fd_F3: { title: 'F3 problem', rows: [['Problem', 'Periodic 3D flow, 16³ grid, Taylor–Green initial state, ν = 0.001, Δt = 0.05, 10 steps. Gradient with respect to the initial velocity.'], ['Sweep', 'ε from 5 to 10⁻⁴, 10 directions.']] },
  rollout: { title: 'rollout sweep', rows: [
    ['Problem', 'Triply periodic 3D flow, 20³ grid, Taylor–Green initial state, ν = 0.001, Δt = 0.05.'],
    ['Sweep', 'Rollout length doubled from 40 to 81,920 steps. At each length: one gradient of the sum of the squared final state with respect to the initial velocity.'],
    ['Failure', 'Out of memory on the 80 GB device, or a gradient with non-finite entries. Longer rollouts are skipped after the first failure.'],
    ['Recorded', 'Gradient norm, wall time of the whole call, and peak GPU and host memory.'],
    ['Hardware', HW],
  ] },
  drag_opt: { title: 'drag minimization (F2)', rows: [
    ['Flow', 'The cylinder benchmark at 10 cells per diameter (220 × 41 cells), Re = 20, simulated to t = 4.'],
    ['Design variable', 'The inflow speed at the 41 cell heights of the inlet. Starts from the benchmark’s parabola.'],
    ['Constraints', 'Fixed flow rate (mean speed 0.2) and 0 ≤ u ≤ 0.3 at every height, enforced by a projection inside the loss and after every update.'],
    ['Objective', 'C<sub>D</sub> divided by the solver’s own C<sub>D</sub> for the parabola.'],
    ['Optimizer', 'Adam, learning rate 0.01, at most 100 iterations. Stops after 10 iterations without a 0.1% improvement.'],
    ['Boundaries', 'As in the cylinder benchmark: no-slip walls and cylinder, outlet with zero normal gradient and p = 0.'],
  ] },
  recovery: { title: 'initial condition recovery (F3)', rows: [
    ['Flow', 'Triply periodic cube [0, 2π]³, 16³ grid, ν = 0.01, Δt = 0.02, 100 steps.'],
    ['Unknown', 'The initial velocity field: 16³ × 3 = 12,288 values. True field: random and divergence-free, energy around wavenumber 2, unit peak speed. Initial guess: zero.'],
    ['Objective', 'Mean squared difference between the final state reached from the guess and the target. Each solver fits its own target, computed by its own forward pass from the true field.'],
    ['Error shown', 'Relative ℓ₂ difference between the recovered and the true initial field. Curves show seed 0 of 3.'],
    ['Adam', 'Learning rate 0.001, at most 500 iterations, stops after 50 iterations without improvement.'],
    ['L-BFGS', LBFGS + ' At most 100 iterations.'],
    ['Projection', 'The gradient, not the iterate, is projected onto divergence-free fields in Fourier space: before each Adam update, and at every L-BFGS evaluation including line-search trials.'],
  ] },
  topopt: { title: 'compliance minimization (S)', rows: [
    ['Domain', 'Beam 2 × 1 × 1, 16 × 2 × 8 hexahedral elements (256 densities).'],
    ['Boundaries', 'All nodes at x = 0 clamped. Total force 1, pointing up (+z), on a one-element patch at the lower corner of the face x = 2.'],
    ['Material', 'Linear elastic, ν = 0.3. Stiffness E(ρ) = E<sub>min</sub> + (E<sub>max</sub> − E<sub>min</sub>)·ρ³ with E<sub>min</sub> = 10⁻³·E<sub>max</sub> (SIMP, exponent 3).'],
    ['Objective', 'Compliance Fᵀu plus 50·(mean ρ − 0.5)², a soft penalty that holds the material at 50%. No density filter.'],
    ['Optimizer', 'Adam, learning rate 0.05, up to 2,500 iterations, stops after 100 without improvement. ρ starts uniform at 0.5 and is clipped to [10⁻³, 1] after every update.'],
  ] },
  conductivity: { title: 'conductivity inversion (H)', rows: [
    ['Domain', 'Plate 2 × 1, one layer of 16 × 8 hexahedral elements (128 densities).'],
    ['Boundaries', 'T = 0 on the edge x = 0. Uniform heat flux, total 1, into the edge x = 2. The other faces are insulated.'],
    ['Material', 'Conductivity k(ρ) = k<sub>min</sub> + (1 − k<sub>min</sub>)·ρ³ with k<sub>min</sub> = 10⁻³.'],
    ['Target', 'Temperatures of a density made of two Gaussians of amplitude 1 and width 0.15, centred at (0.6, 0.5) and (1.4, 0.5). Computed once by a reference finite-element solve, the same for every solver.'],
    ['Objective', 'Sum over all mesh nodes of (T − T<sub>target</sub>)².'],
    ['Optimizer', LBFGS + ' 1,000 iterations, starting from ρ = 0.5. It works on a latent variable z with ρ³ affine in sigmoid(z), which keeps ρ in [10⁻³, 1].'],
  ] },
};
