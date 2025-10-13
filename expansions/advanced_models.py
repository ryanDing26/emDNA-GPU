# =====================================================================
# Advanced Energy Models
# =====================================================================
import torch
import numpy as np
from typing import Optional
import torch.nn.functional as F

class WormLikeChainModel:
    """Worm-like chain model for DNA mechanics"""
    
    def __init__(self, persistence_length: float = 500.0, 
                 contour_length_per_bp: float = 3.4):
        self.Lp = persistence_length  # Persistence length in Angstroms
        self.a = contour_length_per_bp  # Contour length per bp
        
    def compute_bending_energy(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Compute bending energy using WLC model
        
        Args:
            positions: (N, 3) tensor of base pair positions
            
        Returns:
            Bending energy in kT units
        """
        # Compute tangent vectors
        tangents = positions[1:] - positions[:-1]
        tangents = F.normalize(tangents, dim=1)
        
        # Compute bending angles
        cos_angles = torch.sum(tangents[:-1] * tangents[1:], dim=1)
        cos_angles = torch.clamp(cos_angles, -1.0, 1.0)
        
        # WLC bending energy
        kT = 4.14  # pN*nm at room temperature
        energy = (kT * self.a / (2 * self.Lp)) * torch.sum(1 - cos_angles)
        
        return energy
    
    def compute_stretching_energy(self, positions: torch.Tensor, 
                                 rest_length: float) -> torch.Tensor:
        """
        Compute stretching energy
        
        Args:
            positions: (N, 3) tensor of base pair positions
            rest_length: Rest length of DNA
            
        Returns:
            Stretching energy in kT units
        """
        # Compute end-to-end distance
        L = torch.norm(positions[-1] - positions[0])
        
        # Stretching modulus (typical value for DNA)
        K = 1200.0  # pN
        kT = 4.14  # pN*nm
        
        # Harmonic stretching energy
        energy = (K / (2 * kT)) * (L - rest_length)**2
        
        return energy