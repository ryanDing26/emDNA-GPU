import numpy as np
from enum import Enum
from typing import Optional, List
from dataclasses import dataclass, field

class BoundaryCondition(Enum):
    FREE = 0        # No constraints
    CLAMPED = 1     # Fixed both ends position and orientation (EEDR)
    ANCHORED = 2    # Fixed end-to-end distance only (EED)
    ELASTIC = 3     # Spring-like constraint on end-to-end
    PULLING = 4     # External force applied

class ConstraintMethod(Enum):
    PENALTY = 0     # Soft constraints via penalty method
    REDUCTION = 1   # Hard constraints via DOF reduction

@dataclass
class DNAConstraints:
    """Constraints for DNA optimization"""
    # End-to-end constraints
    target_distance: Optional[float] = None  # Target end-to-end distance (Angstroms)
    target_rotation: Optional[np.ndarray] = None  # Target rotation matrix
    
    # Elastic constraints
    spring_constant: float = 1.0  # Spring constant for elastic constraint (pN/Angstrom)
    
    # External forces/torques
    force: np.ndarray = field(default_factory=lambda: np.zeros(3))  # External force (pN)
    torque: np.ndarray = field(default_factory=lambda: np.zeros(3))  # External torque (pN·nm)
    
    # Frozen steps (indices of steps that should not be optimized)
    frozen_steps: List[int] = field(default_factory=list)
    
    # Constraint method
    constraint_method: ConstraintMethod = ConstraintMethod.PENALTY
    penalty_weight: float = 1000.0  # Weight for penalty method
    
    # Electrostatics
    enable_electrostatics: bool = False
    ionic_strength: float = 0.15  # Molar concentration
    temperature: float = 298.15  # Kelvin
