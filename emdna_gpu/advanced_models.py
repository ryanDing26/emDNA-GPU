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

class ElectrostaticModel:
    """Advanced electrostatic model for DNA"""
    
    def __init__(self, salt_concentration: float = 0.15, temperature: float = 298):
        """
        Initialize electrostatic model
        
        Args:
            salt_concentration: Salt concentration in M
            temperature: Temperature in K
        """
        self.salt = salt_concentration
        self.T = temperature
        
        # Calculate Debye length
        epsilon_r = 78.5  # Relative permittivity of water
        epsilon_0 = 8.854e-12  # Vacuum permittivity (F/m)
        e = 1.602e-19  # Elementary charge (C)
        k_B = 1.381e-23  # Boltzmann constant (J/K)
        N_A = 6.022e23  # Avogadro's number
        
        # Debye length in Angstroms
        self.debye_length = np.sqrt(
            epsilon_r * epsilon_0 * k_B * self.T / 
            (2 * N_A * e**2 * self.salt * 1000)
        ) * 1e10
        
    def compute_electrostatic_energy(self, positions: torch.Tensor, 
                                    charges: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute electrostatic energy using Debye-Hückel approximation
        
        Args:
            positions: (N, 3) tensor of positions
            charges: (N,) tensor of charges (default: -2e per bp)
            
        Returns:
            Electrostatic energy in kT units
        """
        if charges is None:
            # Default: 2 negative charges per bp
            charges = -2.0 * torch.ones(len(positions), device=positions.device)
        
        # Compute pairwise distances
        N = len(positions)
        energy = torch.tensor(0.0, device=positions.device)
        
        # Vectorized pairwise computation
        pos_expanded = positions.unsqueeze(1)  # (N, 1, 3)
        pos_tiled = positions.unsqueeze(0)     # (1, N, 3)
        
        distances = torch.norm(pos_expanded - pos_tiled, dim=2)  # (N, N)
        distances = distances + torch.eye(N, device=positions.device) * 1e10  # Avoid self
        
        # Screened Coulomb potential
        exp_factor = torch.exp(-distances / self.debye_length)
        interaction = exp_factor / distances
        
        # Charge-charge interactions
        charge_matrix = charges.unsqueeze(1) * charges.unsqueeze(0)
        
        # Sum upper triangle (avoid double counting)
        mask = torch.triu(torch.ones_like(distances), diagonal=1)
        energy = 0.5 * torch.sum(charge_matrix * interaction * mask)
        
        # Convert to kT units
        k_e = 332.0  # Coulomb constant in kcal/(mol*e^2*Å)
        kT = 0.592  # kcal/mol at 298K
        energy = energy * k_e / kT
        
        return energy