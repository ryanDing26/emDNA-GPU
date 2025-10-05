"""
Tests for energy minimization functionality
"""
import pytest
import torch
from emdna_gpu import DNAStructure, EnergyMinimizer

class TestEnergyMinimizer:
    def test_torch_minimization(self):
        dna = DNAStructure(n_bp=50)
        minimizer = EnergyMinimizer(dna)
        results = minimizer.minimize_torch(method="adam")
        assert "final_energy" in results
        assert results["converged"] is not None
    
    def test_scipy_minimization(self):
        dna = DNAStructure(n_bp=30)
        minimizer = EnergyMinimizer(dna)
        results = minimizer.minimize_scipy()
        assert "final_energy" in results