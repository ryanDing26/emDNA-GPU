import logging
import numpy as np
from emdna_gpu.core import ProteinBinding, DNAStructure
from emdna_gpu.minimizer import EnergyMinimizer

logger = logging.getLogger(__name__)

# Example usage and test functions
def example_minimization():
    """Example: Basic energy minimization"""
    logger.info("=== Basic Energy Minimization Example ===")
    
    # Create a 100 bp DNA structure
    dna = DNAStructure(n_bp=100, sequence="ACGTACGTACGT" * 8 + "ACGT")
    
    # Add a protein binding site
    protein = ProteinBinding(
        position=50,
        rotation=np.eye(3),
        translation=np.array([0, 0, 0]),
        energy_contribution=-5.0,
        stiffness_modifier=2.0
    )
    dna.add_protein(protein)
    
    # Create minimizer
    minimizer = EnergyMinimizer(dna)
    
    # Run minimization
    results = minimizer.minimize_torch(method="adam")
    
    print(f"Final energy: {results['final_energy']:.3f} kT")
    print(f"Converged: {results['converged']}")
    print(f"Iterations: {results['iterations']}")
    
    return dna, results

def main():
    example_minimization()

if __name__ == "__main__":
    main()