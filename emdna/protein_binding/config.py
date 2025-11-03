import numpy as np
from enum import Enum
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

class CollectionType(Enum):
    """Boundary condition types for protein binding"""
    CLAMPED = 0  # EEDR - End-to-end distance and rotation
    PULLING = 1  # External force applied


@dataclass
class ProteinBindingConfig:
    """Configuration for protein binding ramp minimization"""
    # Collection type
    collection_type: CollectionType = CollectionType.CLAMPED
    
    # Base DNA configuration
    base_sequence: str = ""
    base_params: Optional[np.ndarray] = None  # (n_steps, 6) step parameters
    base_frozen_domains: List[Tuple[int, int]] = field(default_factory=list)
    
    # Protein configuration
    protein_params: Optional[np.ndarray] = None  # (n_protein_steps, 6)
    protein_binding_sites: List[int] = field(default_factory=list)  # Indices where proteins bind
    
    # Ramping
    ramp_sampling: int = 100  # Number of ramp steps
    
    # Pulling force (if CollectionType.PULLING)
    pulling_force: np.ndarray = field(default_factory=lambda: np.zeros(3))  # (x, y, z) in pN
    
    # Output
    output_dir: Path = Path(".")
    save_intermediate: bool = True