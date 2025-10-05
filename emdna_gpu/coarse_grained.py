# =====================================================================
# Coarse-Grained Models
# =====================================================================

import torch
import numpy as np
import torch.nn.functional as F
from scipy.interpolate import CubicSpline

class CoarseGrainedDNA:
    """Coarse-grained DNA model for large-scale simulations"""
    
    def __init__(self, n_segments: int, bp_per_segment: int = 10, device=None):
        """
        Initialize coarse-grained DNA
        
        Args:
            n_segments: Number of coarse-grained segments
            bp_per_segment: Base pairs per segment
        """
        self.n_segments = n_segments
        self.bp_per_segment = bp_per_segment
        self.n_bp_total = n_segments * bp_per_segment
        self.device = device or torch.device('cpu')
        
        # Segment positions and orientations
        self.positions = torch.zeros((n_segments, 3), device=self.device)
        self.orientations = torch.eye(3, device=self.device).repeat(n_segments, 1, 1)
        
        # Effective parameters
        self.segment_length = bp_per_segment * 3.4  # Angstroms
        self.kuhn_length = 1000.0  # Effective Kuhn length
        
    def compute_energy(self) -> torch.Tensor:
        """Compute coarse-grained energy"""
        energy = torch.tensor(0.0, device=self.device)
        
        # Bond stretching energy
        for i in range(self.n_segments - 1):
            bond_vec = self.positions[i+1] - self.positions[i]
            bond_length = torch.norm(bond_vec)
            energy += 0.5 * 100.0 * (bond_length - self.segment_length)**2
        
        # Bending energy (simplified)
        for i in range(1, self.n_segments - 1):
            v1 = self.positions[i] - self.positions[i-1]
            v2 = self.positions[i+1] - self.positions[i]
            
            v1_norm = F.normalize(v1, dim=0)
            v2_norm = F.normalize(v2, dim=0)
            
            cos_angle = torch.dot(v1_norm, v2_norm)
            energy += (self.kuhn_length / self.segment_length) * (1 - cos_angle)
        
        # Excluded volume
        for i in range(self.n_segments - 2):
            for j in range(i+2, self.n_segments):
                dist = torch.norm(self.positions[j] - self.positions[i])
                if dist < self.segment_length:
                    energy += 100.0 * (self.segment_length / dist)**12
        
        return energy
    
    def to_atomistic(self, structure_template):
        """Convert coarse-grained to atomistic representation"""
        # Interpolate between segment positions
        segment_positions = self.positions.cpu().numpy()
        
        # Create cubic spline interpolation
        t_segments = np.linspace(0, 1, self.n_segments)
        t_bp = np.linspace(0, 1, self.n_bp_total)
        
        # Interpolate each coordinate
        atomistic_positions = np.zeros((self.n_bp_total, 3))
        for dim in range(3):
            spline = CubicSpline(t_segments, segment_positions[:, dim])
            atomistic_positions[:, dim] = spline(t_bp)
        
        # Update structure template
        structure_template.positions = torch.from_numpy(atomistic_positions).to(self.device)
        
        return structure_template