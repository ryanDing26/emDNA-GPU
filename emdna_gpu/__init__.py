"""
emDNA GPU - GPU-accelerated DNA energy minimization
"""

__version__ = "1.0.0"

from .core import (
    DNAStructure,
    DNAParameters,
    ProteinBinding,
)
from .minimizer import EnergyMinimizer
from .constraints import ConstraintManager
from .analysis import SequenceAnalyzer
from .gpu_utils import GPUManager, DeviceType
from .io import FileIO
import logging

__all__ = [
    "DNAStructure",
    "DNAParameters", 
    "ProteinBinding",
    "EnergyMinimizer",
    "ConstraintManager",
    "SequenceAnalyzer",
    "GPUManager",
    "DeviceType",
    "FileIO",
]

# Logging shared across all relevant files
def setup_logging(level=logging.INFO):
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

setup_logging()