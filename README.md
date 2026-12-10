<p align="center">
  <img src="docs/figures/logo.webp" width="560" alt="Mosaic">
</p>

# Mosaic

Mosaic benchmarks differentiable physics solvers on accuracy, gradient quality and cost, in compute and in development effort.

<a href="https://docs.pasteurlabs.ai/projects/mosaic/stable/results/"><img src="https://img.shields.io/badge/%F0%9F%93%8A_results-browse-3b6fb6" alt="Results"></a>
<a href="#run-the-benchmark"><img src="https://img.shields.io/badge/%E2%96%B6_run-the_benchmark-555" alt="Run"></a>
<a href="#use-solvers-in-your-own-code"><img src="https://img.shields.io/badge/%F0%9F%A7%A9_use-in_your_code-555" alt="Use"></a>
<a href="#contribute"><img src="https://img.shields.io/badge/%F0%9F%A4%9D_contribute-add_a_solver-555" alt="Contribute"></a>
<a href="https://docs.pasteurlabs.ai/projects/mosaic/stable/"><img src="https://img.shields.io/badge/docs-stable-3b6fb6" alt="Stable docs"></a>
<a href="https://arxiv.org/abs/2606.27895"><img src="https://img.shields.io/badge/paper-arXiv-b31b1b" alt="Paper"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green" alt="License"></a>

![Overview of Mosaic: diverse solvers are wrapped behind a uniform containerized interface (Tesseract), enabling cross-solver comparison on shared benchmark tasks across different physical domains.](docs/figures/visual_abstract.png)

## What Mosaic measures

If you optimize or train _through_ a simulation, the solver has to return a correct forward prediction and a usable gradient (the vector–Jacobian product, VJP). Mosaic checks both. For every solver and setup, it reports:

- **Forward accuracy**
  - error against analytic solutions, literature values and converged high-resolution runs, across resolution and viscosity
  - physical laws such as a divergence-free velocity field
  - agreement with the other solvers
- **Gradient quality**
  - agreement with finite differences, in direction and magnitude, and with analytic gradients where they exist
  - how accuracy holds up as the rollout lengthens, and through a chain of solver calls
  - the conditioning of the Jacobian, from its singular values
  - whether a gradient-based optimizer makes progress through the solver, and how many iterations it needs
- **Compute cost**
  - wall-clock time of the forward and VJP calls, across problem size and rollout length
  - peak memory
  - how large a problem or how long a rollout a solver handles before it runs out of memory or time
- **Development cost**
  - the effort it took to make the solver run each setup, from L0 (nothing beyond expected tweaks) to L3 (changing the solver itself)
  - the reason and evidence for every intervention
  - deviations, where a solver runs a substitute for part of the prescribed setup, and their effect on the results

Each solver is packaged as a [Tesseract](https://github.com/pasteurlabs/tesseract-core) container with a uniform `apply` / `vjp` interface, so a single harness can compare solvers across languages and AD frameworks (JAX, PyTorch, Julia, hand-written C++ adjoints). The [solver reference](https://docs.pasteurlabs.ai/projects/mosaic/stable/solvers.html) lists every solver with its numerics and its intervention record.

## 📊 Results

**[Browse the benchmark results →](https://docs.pasteurlabs.ai/projects/mosaic/stable/results/)**

The results overview, refreshed on each release, shows the checks, cost, effort and deviations of every solver on every setup. Each setup has its own page with every plot. For findings drawn from these results, see the [paper](https://arxiv.org/abs/2606.27895).

## 📖 Documentation

Two versions are published. You most likely want [stable](https://docs.pasteurlabs.ai/projects/mosaic/stable/), which tracks the latest release and shows results from a single run of all solvers. [Latest](https://docs.pasteurlabs.ai/projects/mosaic/latest/) tracks the `main` branch and may combine results from different runs.

- [Overview](https://docs.pasteurlabs.ai/projects/mosaic/stable/)
- [Results](https://docs.pasteurlabs.ai/projects/mosaic/stable/results/)
- [Solvers](https://docs.pasteurlabs.ai/projects/mosaic/stable/solvers.html)
- [Run the benchmark](https://docs.pasteurlabs.ai/projects/mosaic/stable/getting-started.html)
- [Use a solver in your code](https://docs.pasteurlabs.ai/projects/mosaic/stable/standalone.html)
- [Contributing guide](https://docs.pasteurlabs.ai/projects/mosaic/stable/contributing.html)
- [Paper](https://arxiv.org/abs/2606.27895)

> [!TIP]
> **Reproducing our paper?** See the [`v0.3+paper-repro`](https://github.com/pasteurlabs/mosaic/releases/tag/v0.3%2Bpaper-repro) release for the code, results, and step-by-step instructions.

---

## Run the benchmark

Mosaic needs Python ≥ 3.11 and Docker. To run every solver, you need Linux with Docker Engine, an NVIDIA GPU and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html). Without a GPU, `--gpus none` restricts a run to the CPU-only solvers. macOS and Windows are not supported ([why](https://docs.pasteurlabs.ai/projects/mosaic/stable/getting-started.html#requirements)).

```bash
git clone https://github.com/pasteurlabs/mosaic && cd mosaic
uv sync && source .venv/bin/activate   # or: pip install -e .
mosaic run -p thermal-mesh --suites forward --gpus none --debug
```

The last command builds the CPU-only heat-transfer solvers and runs a reduced forward check, which works without a GPU. [Run the benchmark](https://docs.pasteurlabs.ai/projects/mosaic/stable/getting-started.html) covers the full run, choosing what runs, resuming, reading the output and troubleshooting.

## Use solvers in your own code

Every solver is a standalone Tesseract that you can call from your own JAX or PyTorch code without the benchmark harness. CI publishes each solver's image, so you can differentiate through it with [tesseract-jax](https://github.com/pasteurlabs/tesseract-jax) right away:

```bash
pip install -e . tesseract-jax
```

```python
import jax
import jax.numpy as jnp
from tesseract_core import Tesseract
from tesseract_jax import apply_tesseract
from mosaic import get_solver_image
from mosaic.mosaic_shared.problems.navier_stokes_grid import make_vortex_ic

inputs = {"v0": make_vortex_ic(N=64, seed=42), "viscosity": jnp.array([0.01]), "steps": 50}

with Tesseract.from_image(get_solver_image("navier-stokes-grid/exponax")) as t:
    def loss(v0):
        return jnp.mean(apply_tesseract(t, {**inputs, "v0": v0})["result"] ** 2)

    grad_v0 = jax.grad(loss)(inputs["v0"])
```

Each solver directory carries its own copy of the canonical schemas, so you can also copy one out of the repository, adapt it and build it on its own. [Use a solver in your code](https://docs.pasteurlabs.ai/projects/mosaic/stable/standalone.html) covers the inputs and outputs, PyTorch, running without Docker, adapting a solver, mesh solvers and GPUs.

## Contribute

Mosaic is designed to grow with its community. There are three main ways to contribute, roughly in order of scope:

- **Tune an existing solver** and record what you changed in its intervention record. See [tuning an existing solver](https://docs.pasteurlabs.ai/projects/mosaic/stable/contributing.html#tuning-an-existing-solver).
- **Add a solver** to an existing domain, in a directory under `mosaic/tesseracts/<domain>/<solver-name>/`. See [Add a solver](https://docs.pasteurlabs.ai/projects/mosaic/stable/add-solver.html).
- **Add a problem** for new physics, scaffolded with `mosaic new-domain <name> --from-template <template>`. See [Add a problem](https://docs.pasteurlabs.ai/projects/mosaic/stable/add-problem.html).

The [contributing guide](https://docs.pasteurlabs.ai/projects/mosaic/stable/contributing.html) covers the development setup, the pull request workflow and the conventions. [CONTRIBUTING.md](CONTRIBUTING.md) has the contributor license agreement and the code of conduct. For questions, [open an issue](https://github.com/pasteurlabs/mosaic/issues) or visit the [Tesseract Forum](https://si-tesseract.discourse.group/).

## Project structure

```
mosaic/
  benchmarks/             # evaluation harness (Python package: mosaic.benchmarks)
    cli/                  # command-line interface, one module per subcommand
    core/                 # runner, config, hardware detection, solver discovery, intervention records
    problems/             # one package per problem (ns-grid, ns-3d-grid, buoyancy-grid, structural-mesh, thermal-mesh)
      shared/             # suite kernels shared across problems (forward, gradient, cost, optimization, ics)
        plots/            # plotting infrastructure
  mosaic_shared/          # canonical schemas and shared types, copied into every solver directory
  templates/              # templates for scaffolding new domains
  tesseracts/             # solvers, one Tesseract per directory
    buoyancy-grid/        # buoyancy-driven flow with a transported scalar, 2D
    navier-stokes-grid/   # incompressible flow on grids, 2D and 3D
    structural-mesh/      # linear elasticity on hexahedral meshes
    thermal-mesh/         # steady heat conduction on hexahedral meshes
tests/                    # unit and integration tests (run with pytest)
docs/                     # Quarto documentation site (_quarto.yml)
  *.qmd                   # the pages: overview, guides, solver reference
  results/                # results overview and one page per setup
  figures/                # images shown on the pages
  assets/                 # theme and page scripts
  scripts/                # generators for the results pages and the solver reference, figure scripts
  Makefile                # builds the site (cd docs && make html)
```

## Citation

If you use Mosaic in your research, please cite the paper ([arXiv:2606.27895](https://arxiv.org/abs/2606.27895)):

```bibtex
@inproceedings{rehmann2026mosaic,
  title     = {Mosaic: A Benchmark Suite for Differentiable Physics Solvers},
  author    = {Rehmann, Andrin and Zimmermann, Heiko and H{\"a}fner, Dion},
  booktitle = {Advances in Neural Information Processing Systems},
  note      = {Evaluations and Datasets Track},
  year      = {2026},
  eprint    = {2606.27895},
  archivePrefix = {arXiv},
  primaryClass  = {physics.comp-ph}
}
```

## License

Apache 2.0. Individual solvers retain their upstream licenses, documented per solver in the repository.
