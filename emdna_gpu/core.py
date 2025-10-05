import torch
import logging
import numpy as np
from typing import Optional, List
from dataclasses import dataclass
from .gpu_utils import GPUManager

logger = logging.getLogger(__name__)

@dataclass
class DNAParameters:
    """Base-pair step parameters for DNA modeling"""
    twist: float = 34.3  # degrees
    roll: float = 0.0
    tilt: float = 0.0
    rise: float = 3.4  # Angstroms
    slide: float = 0.0
    shift: float = 0.0
    
    # Elastic constants (stiffness parameters)
    k_twist: float = 0.026  # kT/deg^2
    k_roll: float = 0.038
    k_tilt: float = 0.038
    k_stretch: float = 150.0  # kT/A^2
    k_slide: float = 150.0
    k_shift: float = 150.0
    
    # Persistence length
    persistence_length: float = 500.0  # Angstroms

@dataclass
class ProteinBinding:
    """Protein binding site information"""
    position: int  # Base-pair position
    rotation: np.ndarray  # 3x3 rotation matrix
    translation: np.ndarray  # 3D translation vector
    energy_contribution: float = 0.0
    stiffness_modifier: float = 1.0

class DNAStructure:
    """Represents a DNA structure with GPU acceleration"""
    
    def __init__(self, 
                 n_bp: int,
                 sequence: Optional[str] = None,
                 params: Optional[DNAParameters] = None,
                 device: Optional[torch.device] = None):
        """
        Initialize DNA structure
        
        Args:
            n_bp: Number of base pairs
            sequence: DNA sequence (optional)
            params: DNA parameters (optional)
            device: Computation device (auto-detected if None)
        """
        self.n_bp = n_bp
        self.sequence = sequence or 'A' * n_bp
        self.params = params or DNAParameters()
        self.device = device or GPUManager.get_device()
        
        # Initialize base-pair frames (position and orientation)
        self.positions = torch.zeros((n_bp, 3), device=self.device, dtype=torch.float32)
        self.orientations = torch.eye(3, device=self.device, dtype=torch.float32).repeat(n_bp, 1, 1)
        
        # Initialize step parameters
        self.step_params = torch.zeros((n_bp - 1, 6), device=self.device, dtype=torch.float32)
        self._init_default_params()
        
        # Protein binding sites
        self.proteins: List[ProteinBinding] = []
        
        # Constraints
        self.fixed_ends = False
        self.circular = False
        
    def _init_default_params(self):
        """Initialize default step parameters"""
        self.step_params[:, 0] = self.params.twist
        self.step_params[:, 1] = self.params.roll
        self.step_params[:, 2] = self.params.tilt
        self.step_params[:, 3] = self.params.rise
        self.step_params[:, 4] = self.params.slide
        self.step_params[:, 5] = self.params.shift
    
    def add_protein(self, binding: ProteinBinding):
        """Add a protein binding site"""
        self.proteins.append(binding)
        logger.info(f"Added protein at position {binding.position}")
    
    def set_circular(self, circular: bool = True):
        """Set DNA as circular (closed) or linear (open)"""
        self.circular = circular
        logger.info(f"DNA topology set to {'circular' if circular else 'linear'}")
    
    def compute_energy(self) -> torch.Tensor:
        """
        Compute total energy of the DNA structure
        
        Returns:
            Total energy in kT units
        """
        energy = torch.tensor(0.0, device=self.device)
        
        # Elastic energy from deformations
        elastic_energy = self._compute_elastic_energy()
        energy += elastic_energy
        
        # Protein binding energy
        protein_energy = self._compute_protein_energy()
        energy += protein_energy
        
        # Electrostatic energy (simplified)
        electrostatic_energy = self._compute_electrostatic_energy()
        energy += electrostatic_energy
        
        # Constraint energy (if circular)
        if self.circular:
            constraint_energy = self._compute_constraint_energy()
            energy += constraint_energy
        
        return energy
    
    def _compute_elastic_energy(self) -> torch.Tensor:
        """Compute elastic deformation energy"""
        energy = torch.tensor(0.0, device=self.device)
        
        # Reference parameters
        ref_params = torch.tensor([
            self.params.twist, self.params.roll, self.params.tilt,
            self.params.rise, self.params.slide, self.params.shift
        ], device=self.device)
        
        # Stiffness matrix (diagonal for simplicity)
        stiffness = torch.tensor([
            self.params.k_twist, self.params.k_roll, self.params.k_tilt,
            self.params.k_stretch, self.params.k_slide, self.params.k_shift
        ], device=self.device)
        
        # Compute deviations from equilibrium
        deviations = self.step_params - ref_params
        
        # Elastic energy: 0.5 * k * (x - x0)^2
        energy = 0.5 * torch.sum(stiffness * deviations**2)
        
        return energy
    
    def _compute_protein_energy(self) -> torch.Tensor:
        """Compute protein binding energy contributions"""
        energy = torch.tensor(0.0, device=self.device)
        
        for protein in self.proteins:
            # Add binding energy
            energy += protein.energy_contribution
            
            # Add local distortion energy
            if protein.position < self.n_bp - 1:
                # Modify local stiffness due to protein binding
                local_energy = self._compute_local_distortion(protein)
                energy += local_energy
        
        return energy
    
    def _compute_local_distortion(self, protein: ProteinBinding) -> torch.Tensor:
        """Compute local distortion energy due to protein binding"""
        # Simplified model: protein binding increases local stiffness
        idx = protein.position
        if idx >= self.n_bp - 1:
            return torch.tensor(0.0, device=self.device)
        
        # Get local step parameters
        local_params = self.step_params[idx]
        
        # Apply stiffness modifier
        modified_stiffness = protein.stiffness_modifier * torch.tensor([
            self.params.k_twist, self.params.k_roll, self.params.k_tilt,
            self.params.k_stretch, self.params.k_slide, self.params.k_shift
        ], device=self.device)
        
        # Reference parameters
        ref_params = torch.tensor([
            self.params.twist, self.params.roll, self.params.tilt,
            self.params.rise, self.params.slide, self.params.shift
        ], device=self.device)
        
        deviations = local_params - ref_params
        local_energy = 0.5 * torch.sum(modified_stiffness * deviations**2)
        
        return local_energy
    
    def _compute_electrostatic_energy(self) -> torch.Tensor:
        """Compute simplified electrostatic energy"""
        # Debye-Hückel approximation for DNA-DNA electrostatic repulsion
        debye_length = 10.0  # Angstroms (physiological salt)
        charge_density = -2.0 / self.params.rise  # charges per Angstrom
        
        energy = torch.tensor(0.0, device=self.device)
        
        # Compute pairwise distances (simplified - only non-adjacent)
        for i in range(self.n_bp - 2):
            for j in range(i + 2, min(i + 10, self.n_bp)):  # Local interactions only
                dist = torch.norm(self.positions[j] - self.positions[i])
                if dist > 0:
                    # Screened Coulomb potential
                    interaction = torch.exp(-dist / debye_length) / dist
                    energy += charge_density**2 * interaction
        
        return energy * 332.0  # Convert to kT units
    
    def _compute_constraint_energy(self) -> torch.Tensor:
        """Compute constraint energy for circular DNA"""
        if not self.circular:
            return torch.tensor(0.0, device=self.device)
        
        # End-to-end distance constraint
        end_distance = torch.norm(self.positions[-1] - self.positions[0])
        
        # Orientation constraint
        orientation_diff = torch.norm(self.orientations[-1] - self.orientations[0])
        
        # Penalty for violating constraints
        k_constraint = 1000.0  # Large stiffness for hard constraint
        energy = k_constraint * (end_distance**2 + orientation_diff**2)
        
        return energy
    
    def update_structure(self):
        """Update 3D structure from step parameters"""
        # Reset to origin
        self.positions[0] = torch.zeros(3, device=self.device)
        self.orientations[0] = torch.eye(3, device=self.device)
        
        # Build structure step by step
        for i in range(self.n_bp - 1):
            # Get step parameters
            twist, roll, tilt = self.step_params[i, :3]
            rise, slide, shift = self.step_params[i, 3:]
            
            # Create rotation matrix from Euler angles
            R = self._euler_to_matrix(twist, roll, tilt)
            
            # Create translation vector
            T = torch.tensor([shift, slide, rise], device=self.device)
            
            # Update next base pair
            self.orientations[i + 1] = torch.matmul(self.orientations[i], R)
            self.positions[i + 1] = self.positions[i] + torch.matmul(self.orientations[i], T)
    
    def _euler_to_matrix(self, twist: torch.Tensor, roll: torch.Tensor, tilt: torch.Tensor) -> torch.Tensor:
        """Convert Euler angles to rotation matrix"""
        # Convert degrees to radians
        twist_rad = twist * np.pi / 180
        roll_rad = roll * np.pi / 180
        tilt_rad = tilt * np.pi / 180
        
        # Compute rotation matrix (ZYX convention for DNA)
        cz, sz = torch.cos(twist_rad), torch.sin(twist_rad)
        cy, sy = torch.cos(roll_rad), torch.sin(roll_rad)
        cx, sx = torch.cos(tilt_rad), torch.sin(tilt_rad)
        
        R = torch.zeros((3, 3), device=self.device)
        R[0, 0] = cy * cz
        R[0, 1] = sx * sy * cz - cx * sz
        R[0, 2] = cx * sy * cz + sx * sz
        R[1, 0] = cy * sz
        R[1, 1] = sx * sy * sz + cx * cz
        R[1, 2] = cx * sy * sz - sx * cz
        R[2, 0] = -sy
        R[2, 1] = sx * cy
        R[2, 2] = cx * cy
        
        return R