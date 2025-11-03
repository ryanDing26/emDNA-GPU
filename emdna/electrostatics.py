import torch
import numpy as np
from emdna.config import device, dtype

class ElectrostaticEnergy:
    """Debye-Hückel electrostatics for DNA"""
    
    def __init__(self, ionic_strength: float = 0.15, temperature: float = 298.15):
        # Physical constants
        self.e = 1.602e-19  # Elementary charge (C)
        self.epsilon0 = 8.854e-12  # Vacuum permittivity (F/m)
        self.epsilon_r = 80.0  # Relative permittivity of water
        self.kB = 1.381e-23  # Boltzmann constant (J/K)
        self.NA = 6.022e23  # Avogadro's number
        
        # Calculate Debye length
        epsilon = self.epsilon0 * self.epsilon_r
        kappa_squared = 2 * self.NA * self.e**2 * ionic_strength * 1000 / (epsilon * self.kB * temperature)
        self.kappa = np.sqrt(kappa_squared) * 1e-10  # Convert to 1/Angstrom
        
        # DNA parameters
        self.charge_per_bp = -2.0  # Two phosphates per base pair
        self.bp_spacing = 3.4  # Angstroms
    
    def compute_energy(self, all_params: torch.Tensor, n_bp: int) -> torch.Tensor:
        """Compute electrostatic energy using Debye-Hückel approximation.
        
        Parameters
        ----------
        all_params: torch.Tensor

        n_bp: int
            Number of base pairs.
        Returns
        -------
        energy: torch.Tensor
            Electrostatic energy
        """
        energy = torch.tensor(0.0, dtype=dtype, device=device)
        
        # Build positions of base pairs
        positions = torch.zeros((n_bp, 3), dtype=dtype, device=device)
        
        for i in range(1, n_bp):
            step_params = all_params[(i-1)*6:i*6]
            positions[i] = positions[i-1]
            positions[i, 2] += step_params[5]  # Add rise
            positions[i, 0] += step_params[3]  # Add shift
            positions[i, 1] += step_params[4]  # Add slide
        
        # Compute pairwise electrostatic interactions
        for i in range(n_bp):
            for j in range(i+2, n_bp):  # Skip nearest neighbors
                r_vec = positions[j] - positions[i]
                r = torch.norm(r_vec)
                
                # Debye-Hückel potential
                energy += (self.charge_per_bp**2 * torch.exp(-self.kappa * r) / r)
        
        # Convert to appropriate energy units (pN·Angstrom)
        energy *= 1389.0  # Conversion factor
        
        return energy
