"""
Example: Circular DNA (minicircle) energy minimization
"""
import torch
import logging
import numpy as np
import matplotlib.pyplot as plt
from emdna_gpu import (
    DNAStructure, 
    EnergyMinimizer, 
    SequenceAnalyzer,
    FileIO
)

logger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_minicircle(n_bp=200, sequence=None):
    """Create and minimize a DNA minicircle"""
    
    # Generate sequence if not provided
    if sequence is None:
        # AT-rich sequence that promotes bending
        repeat_unit = "AAAATTTT"
        sequence = repeat_unit * (n_bp // len(repeat_unit))
        sequence = sequence[:n_bp]
    
    print(f"Creating {n_bp} bp circular DNA")
    print(f"Sequence: {sequence[:50]}...")
    
    # Create DNA structure
    dna = DNAStructure(n_bp=n_bp, sequence=sequence)
    dna.set_circular(True)
    
    # Apply sequence-dependent parameters
    seq_params = SequenceAnalyzer.get_sequence_params(sequence)
    dna.step_params = torch.from_numpy(seq_params).to(dna.device)
    
    # Initial energy
    initial_energy = dna.compute_energy().item()
    print(f"Initial energy: {initial_energy:.3f} kT")
    
    # Energy minimization
    print("\nPerforming energy minimization...")
    minimizer = EnergyMinimizer(dna)
    results = minimizer.minimize_torch(method="lbfgs")
    
    print(f"Final energy: {results['final_energy']:.3f} kT")
    print(f"Energy reduction: {initial_energy - results['final_energy']:.3f} kT")
    print(f"Converged: {results['converged']}")
    
    # Save structure
    FileIO.save_structure(dna, "minicircle.h5")
    FileIO.export_pdb(dna, "minicircle.pdb")
    print("\nStructure saved to minicircle.h5 and minicircle.pdb")
    
    # Visualize energy history
    if results.get('energy_history'):
        plt.figure(figsize=(10, 6))
        plt.plot(results['energy_history'])
        plt.xlabel('Iteration')
        plt.ylabel('Energy (kT)')
        plt.title('Energy Minimization Progress')
        plt.grid(True)
        plt.savefig('energy_history.png')
        print("Energy history plot saved to energy_history.png")
    
    return dna, results

def analyze_minicircle(dna):
    """Analyze the minimized minicircle structure"""
    
    positions = dna.positions.cpu().numpy()
    
    # Calculate radius of gyration
    center = np.mean(positions, axis=0)
    rg = np.sqrt(np.mean(np.sum((positions - center)**2, axis=1)))
    
    # Calculate writhe (simplified)
    n = len(positions)
    writhe = 0
    for i in range(n-1):
        for j in range(i+2, min(i+10, n)):
            # Simplified writhe calculation
            r1 = positions[i] - positions[j]
            r2 = positions[i+1] - positions[j]
            cross = np.cross(r1, r2)
            writhe += np.sum(cross) / (np.linalg.norm(r1) * np.linalg.norm(r2))
    
    print(f"\nStructural Analysis:")
    print(f"Radius of gyration: {rg:.2f} Å")
    print(f"Approximate writhe: {writhe:.3f}")
    print(f"Expected radius: {dna.n_bp * 3.4 / (2 * np.pi):.2f} Å")
    
    # Plot 3D structure
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=2)
    ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2], 
              c='r', s=100, label='Start')
    ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2], 
              c='g', s=100, label='End')
    
    ax.set_xlabel('X (Å)')
    ax.set_ylabel('Y (Å)')
    ax.set_zlabel('Z (Å)')
    ax.set_title('DNA Minicircle Structure')
    ax.legend()
    
    # Equal aspect ratio
    max_range = np.array([
        positions[:, 0].max() - positions[:, 0].min(),
        positions[:, 1].max() - positions[:, 1].min(),
        positions[:, 2].max() - positions[:, 2].min()
    ]).max() / 2.0
    
    mid_x = (positions[:, 0].max() + positions[:, 0].min()) * 0.5
    mid_y = (positions[:, 1].max() + positions[:, 1].min()) * 0.5
    mid_z = (positions[:, 2].max() + positions[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.savefig('minicircle_structure.png', dpi=150)
    print("Structure plot saved to minicircle_structure.png")

if __name__ == "__main__":
    
    # Check GPU availability
    print(f"Using device: {device}")
    
    # Create and minimize minicircle
    dna, results = create_minicircle(n_bp=200)
    
    # Analyze structure
    analyze_minicircle(dna)
    
    print("\n" + "="*50)
    print("Circular DNA example completed successfully!")