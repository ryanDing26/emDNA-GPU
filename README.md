# emDNA GPU

A Python refactor of the emDNA C++ software with GPU acceleration for energy minimization of DNA and DNA-protein complexes.

## Features

- 🚀 **GPU Acceleration**: Energy and gradient evaluation run on the GPU via PyTorch, with automatic fallback to CPU
- 🧬 **DNA Modeling**: Base-pair level DNA structure modeling
- 🔬 **Protein Binding**: Support for protein-DNA complex modeling
- 📊 **Sequence-Dependent**: Incorporates sequence-dependent parametric optimization
- 🔄 **Circular DNA**: Support for closed DNA loops and minicircles

## Under Development

- ⚡ **Multiple Optimizers**: Adam, SGD, L-BFGS, and more
- 📁 **File I/O**: HDF5, PDB, and custom format support
- 🎨 **Visualization**: 3D structure visualization tools
- 📈 **Benchmarks**: Measured CPU vs. GPU timings across sequence lengths

## Installation

Not yet published to PyPI — install from source.

### From source

```bash
git clone https://github.com/ryanDing26/emDNA-GPU.git
cd emDNA-GPU
pip install -e .
```

### Using conda

```bash
conda env create -f environment.yml
conda activate emdna-gpu
pip install -e .
```

## GPU Requirements

- CUDA 11.0+ (for NVIDIA GPUs)
- PyTorch 2.0+
- CuPy (optional, for additional GPU operations)

The software automatically detects and uses available GPUs. Falls back to CPU if no GPU is available.

## Acknowledgments

- Original emDNA C++ implementation by Nicholas Clauvelin and the Olson Lab at Rutgers University
- PyTorch team for GPU acceleration framework
- NVIDIA for CUDA toolkit
