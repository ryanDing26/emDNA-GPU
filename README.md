# emDNA GPU

[![Python Version](https://img.shields.io/pypi/pyversions/emdna-gpu.svg)](https://pypi.org/project/emdna-gpu/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Documentation](https://readthedocs.org/projects/emdna-gpu/badge/?version=latest)](https://emdna-gpu.readthedocs.io)

A Python refactor of the emDNA C++ software with GPU acceleration for energy minimization of DNA and DNA-protein complexes.

## Features

- 🚀 **GPU Acceleration**: Up to 100x speedup using CUDA/PyTorch
- 🧬 **DNA Modeling**: Base-pair level DNA structure modeling
- 🔬 **Protein Binding**: Support for protein-DNA complex modeling
- ⚡ **Multiple Optimizers**: Adam, SGD, L-BFGS, and more
- 📊 **Sequence-Dependent**: Incorporates sequence-specific parameters
- 🔄 **Circular DNA**: Support for closed DNA loops and minicircles
- 📁 **File I/O**: HDF5, PDB, and custom format support
- 🎨 **Visualization**: 3D structure visualization tools

## Installation

### Using pip

```bash
pip install emdna-gpu
```

### Using conda

```bash
conda env create -f environment.yml
conda activate emdna-gpu
```

### From source

```bash
git clone https://github.com/yourusername/emdna-gpu.git
cd emdna-gpu
pip install -e .
```

## Quick Start

```python
from emdna_gpu import DNAStructure, EnergyMinimizer, ProteinBinding

# Create a 100 bp DNA structure
dna = DNAStructure(n_bp=100, sequence="ACGTACGT" * 12 + "ACGT")

# Add a protein binding site
protein = ProteinBinding(position=50, energy_contribution=-5.0)
dna.add_protein(protein)

# Minimize energy
minimizer = EnergyMinimizer(dna)
results = minimizer.minimize_torch(method="adam")

print(f"Final energy: {results['final_energy']:.3f} kT")
```

## GPU Requirements

- CUDA 11.0+ (for NVIDIA GPUs)
- PyTorch 2.0+
- CuPy (optional, for additional GPU operations)

The software automatically detects and uses available GPUs. Falls back to CPU if no GPU is available.

## Documentation

Full documentation available at [https://emdna-gpu.readthedocs.io](https://emdna-gpu.readthedocs.io)

## Examples

See the `examples/` directory for:
- Basic energy minimization
- Circular DNA modeling
- Protein-DNA complexes
- Large-scale simulations
- Jupyter notebook tutorials

## Testing

```bash
pytest tests/
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Original emDNA C++ implementation by Nicholas Clauvelin and the Olson Lab at Rutgers University
- PyTorch team for GPU acceleration framework
- NVIDIA for CUDA toolkit