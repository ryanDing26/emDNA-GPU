"""
Tests for core DNA structure functionality
"""

import torch
import pytest
import numpy as np
from emdna_gpu import DNAStructure, ProteinBinding

class TestDNAStructure:
    def test_initialization(self):
        """Test DNA structure initialization"""
        dna = DNAStructure(n_bp=50)
        assert dna.n_bp == 50
        assert len(dna.sequence) == 50
        assert dna.positions.shape == (50, 3)
        assert dna.orientations.shape == (50, 3, 3)
        
    def test_protein_binding(self):
        """Test adding protein binding sites"""
        dna = DNAStructure(n_bp=100)
        protein = ProteinBinding(
            position=50,
            rotation=np.eye(3),
            translation=np.zeros(3),
            energy_contribution=-5.0
        )
        dna.add_protein(protein)
        assert len(dna.proteins) == 1
        assert dna.proteins[0].position == 50
        
    def test_circular_topology(self):
        """Test circular DNA setup"""
        dna = DNAStructure(n_bp=200)
        dna.set_circular(True)
        assert dna.circular == True
        
    def test_energy_computation(self):
        """Test energy computation"""
        dna = DNAStructure(n_bp=50)
        energy = dna.compute_energy()
        assert isinstance(energy, torch.Tensor)
        assert energy.item() >= 0
        
    def test_structure_update(self):
        """Test structure update from parameters"""
        dna = DNAStructure(n_bp=10)
        initial_pos = dna.positions.clone()
        
        # Modify step parameters
        dna.step_params[:, 0] = 40.0  # Change twist
        dna.update_structure()
        
        # Check that positions changed
        assert not torch.allclose(dna.positions, initial_pos)

if __name__ == "__main__":
    pytest.main([__file__])