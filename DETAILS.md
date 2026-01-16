# emDNA GPU — Package Structure

## Project Overview

A Python refactor of the emDNA C++ software, targeting energy minimization of DNA
and DNA–protein complexes. Energy and gradient evaluation are expressed as PyTorch
tensor operations, so the same code path runs on CPU or CUDA and gradients come from
autograd rather than hand-derived derivatives.

## Directory Structure

```
emDNA-GPU/
├── README.md
├── DETAILS.md
├── pyproject.toml
├── setup.py
├── requirements.txt
├── environment.yml
├── .gitignore
├── basic.py                        # Tetramer enumeration + test-case generation
├── force.txt                       # Cohen2017 tetramer force constants (6x6 per tetramer)
├── step.txt                        # Cohen2017 tetramer equilibrium step parameters
├── emdna/
│   ├── __init__.py
│   ├── config.py                   # Global torch device + float64 dtype
│   ├── geometry.py                 # ZYZ Euler rotations, Lambda vectors, Xi matrix
│   ├── jacobians.py                # Geometric Jacobians for gradient transforms
│   ├── constraints.py              # BoundaryCondition/ConstraintMethod enums, DNAConstraints
│   ├── electrostatics.py           # Debye-Hückel electrostatic energy
│   ├── cg_gpu_optimizer.py         # Conjugate gradient optimizer with line search
│   ├── dna_model.py                # TetramerDNAModel: system matrices, energies, optimizers
│   ├── test_core.py                # Core optimization checks
│   ├── test_binding.py             # Protein binding checks
│   └── protein_binding/
│       ├── __init__.py
│       ├── config.py               # ProteinBindingConfig, CollectionType
│       └── protein_binding.py      # Binding ramps and ramp minimizers
├── examples/
│   └── benchmark_gpu.py            # Benchmark across sequences and boundary conditions
└── expansions/                     # Unfinished sketches; not imported by the package
    ├── advanced_models.py          # Worm-like chain
    ├── coarse_grained.py           # Coarse-grained DNA
    ├── loop_analysis.py            # Loop formation and topology
    ├── ml_optimization.py          # Neural energy prediction
    ├── multi_gpu.py                # Multi-GPU dispatch
    └── sampling.py                 # Monte Carlo sampling
```

## What the Package Does

### 1. Sequence-Dependent Elastic Model
`TetramerDNAModel` parses the Cohen2017 tetramer parameter files (`force.txt`,
`step.txt`), or falls back to generated defaults when no files are given. For a
sequence it assembles a block stiffness matrix `K` and an equilibrium parameter
vector `w0` over the `6 × (n_bp − 1)` degrees of freedom, weighting each tetramer
across the three steps it spans and symmetrizing/regularizing `K`.

### 2. Energy Terms
- **Elastic**: `E = ½ (w − w₀)ᵀ K (w − w₀)`
- **Constraint**: penalty terms per boundary condition — FREE, CLAMPED (end-to-end
  distance and rotation), ANCHORED (distance only), ELASTIC (spring), PULLING
  (force/torque work with twist saturation)
- **Electrostatic**: optional Debye-Hückel pairwise term over base-pair positions

### 3. Optimization
- `optimize_lbfgs_torch` — PyTorch L-BFGS over the autograd graph
- `optimize_cg_torch` — custom `ConjugateGradientOptimizer` (Polak-Ribière with
  automatic restarts, bracketing plus quadratic-interpolation line search)

Both support frozen steps via a boolean DOF mask, and constraint handling by either
penalty terms or degree-of-freedom reduction.

### 4. Protein Binding
`ProteinBindingRamp` linearly interpolates between base and protein-bound step
parameters. `RampMinimizerClamped` and `RampMinimizerPulling` walk that ramp in
`ramp_sampling` increments, re-minimizing at each value and recording energies,
gradient norms, and intermediate configurations.

## Current Status

Implemented and exercised by the checks in `emdna/`: the tetramer model, the elastic
and constraint energy terms, both optimizers, and the protein binding ramp.

Not yet implemented, despite appearing in the roadmap: HDF5/PDB file I/O, 3D
visualization, Adam/SGD optimizers, CuPy kernels, and published benchmark numbers.
Everything under `expansions/` is an unfinished sketch and is not wired into the
package.

The files in `emdna/` named `test_*.py` are currently driven as scripts through their
`__main__` blocks and report pass/fail by return value rather than assertions, so
they do not yet function as a pytest suite.

## Installation

1. **Prerequisites**:
   - Python 3.8+
   - CUDA 11.0+ (optional; CPU is used otherwise)
   - Git

2. **Clone and Install**:
   ```bash
   git clone https://github.com/ryanDing26/emDNA-GPU.git
   cd emDNA-GPU
   pip install -e .
   ```

3. **Verify Installation**:
   ```python
   from emdna.dna_model import TetramerDNAModel

   model = TetramerDNAModel("force.txt", "step.txt")
   K, w0 = model.build_system_matrices("ACGTACGTACGT")
   print(K.shape, w0.shape)
   ```
