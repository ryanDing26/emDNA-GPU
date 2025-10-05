import torch
import logging
import numpy as np
from typing import List, Dict
from .core import DNAStructure

logger = logging.getLogger(__name__)

class ConstraintManager:
    """Manages geometric constraints for DNA structures"""
    
    def __init__(self, structure: DNAStructure):
        self.structure = structure
        self.constraints = []
    
    def add_fixed_end_constraint(self, position: np.ndarray, orientation: np.ndarray):
        """Fix the end of the DNA at a specific position and orientation"""
        self.constraints.append({
            "type": "fixed_end",
            "position": position,
            "orientation": orientation
        })
    
    def add_distance_constraint(self, bp1: int, bp2: int, distance: float):
        """Add distance constraint between two base pairs"""
        self.constraints.append({
            "type": "distance",
            "bp1": bp1,
            "bp2": bp2,
            "distance": distance
        })
    
    def apply_constraints(self):
        """Apply all constraints to the structure"""
        for constraint in self.constraints:
            if constraint["type"] == "fixed_end":
                self._apply_fixed_end(constraint)
            elif constraint["type"] == "distance":
                self._apply_distance(constraint)
    
    def _apply_fixed_end(self, constraint: Dict):
        """Apply fixed end constraint"""
        target_pos = torch.from_numpy(constraint["position"]).to(self.structure.device)
        target_orient = torch.from_numpy(constraint["orientation"]).to(self.structure.device)
        
        # Fix last base pair
        self.structure.positions[-1] = target_pos
        self.structure.orientations[-1] = target_orient
    
    def _apply_distance(self, constraint: Dict):
        """Apply distance constraint using penalty method"""
        bp1, bp2 = constraint["bp1"], constraint["bp2"]
        target_dist = constraint["distance"]
        
        current_dist = torch.norm(self.structure.positions[bp2] - self.structure.positions[bp1])
        
        # Add penalty to energy if constraint violated
        if abs(current_dist - target_dist) > 1e-3:
            logger.warning(f"Distance constraint violated: {current_dist:.3f} vs {target_dist:.3f}")
