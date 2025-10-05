import h5py
import torch
import logging
from typing import Optional
from .core import DNAStructure, ProteinBinding

logger = logging.getLogger(__name__)

class FileIO:
    """Handle file I/O operations"""
    
    @staticmethod
    def save_structure(structure: DNAStructure, filename: str):
        """Save structure to HDF5 file"""
        with h5py.File(filename, 'w') as f:
            # Save basic info
            f.attrs['n_bp'] = structure.n_bp
            f.attrs['sequence'] = structure.sequence
            f.attrs['circular'] = structure.circular
            
            # Save structure data
            f.create_dataset('positions', data=structure.positions.cpu().numpy())
            f.create_dataset('orientations', data=structure.orientations.cpu().numpy())
            f.create_dataset('step_params', data=structure.step_params.cpu().numpy())
            
            # Save protein binding sites
            if structure.proteins:
                protein_group = f.create_group('proteins')
                for i, protein in enumerate(structure.proteins):
                    p_group = protein_group.create_group(f'protein_{i}')
                    p_group.attrs['position'] = protein.position
                    p_group.create_dataset('rotation', data=protein.rotation)
                    p_group.create_dataset('translation', data=protein.translation)
                    p_group.attrs['energy'] = protein.energy_contribution
        
        logger.info(f"Structure saved to {filename}")
    
    @staticmethod
    def load_structure(filename: str, device: Optional[torch.device] = None) -> DNAStructure:
        """Load structure from HDF5 file"""
        with h5py.File(filename, 'r') as f:
            # Load basic info
            n_bp = f.attrs['n_bp']
            sequence = f.attrs['sequence']
            
            # Create structure
            structure = DNAStructure(n_bp, sequence, device=device)
            structure.circular = f.attrs['circular']
            
            # Load structure data
            structure.positions = torch.from_numpy(f['positions'][:]).to(structure.device)
            structure.orientations = torch.from_numpy(f['orientations'][:]).to(structure.device)
            structure.step_params = torch.from_numpy(f['step_params'][:]).to(structure.device)
            
            # Load protein binding sites
            if 'proteins' in f:
                for protein_name in f['proteins']:
                    p_group = f['proteins'][protein_name]
                    binding = ProteinBinding(
                        position=p_group.attrs['position'],
                        rotation=p_group['rotation'][:],
                        translation=p_group['translation'][:],
                        energy_contribution=p_group.attrs['energy']
                    )
                    structure.add_protein(binding)
        
        logger.info(f"Structure loaded from {filename}")
        return structure
    
    @staticmethod
    def export_pdb(structure: DNAStructure, filename: str):
        """Export structure to PDB format"""
        positions = structure.positions.cpu().numpy()
        
        with open(filename, 'w') as f:
            f.write("REMARK   emDNA GPU - DNA Structure\n")
            f.write(f"REMARK   {structure.n_bp} base pairs\n")
            
            # Write atoms (simplified - backbone only)
            for i, pos in enumerate(positions):
                atom_name = "P"  # Phosphate
                res_name = "DNA"
                chain_id = "A"
                res_num = i + 1
                
                f.write(f"ATOM  {i+1:5d}  {atom_name:3s} {res_name:3s} {chain_id:1s}{res_num:4d}    ")
                f.write(f"{pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}")
                f.write(f"  1.00  0.00           P\n")
            
            # Connect atoms
            for i in range(len(positions) - 1):
                f.write(f"CONECT{i+1:5d}{i+2:5d}\n")
            
            f.write("END\n")
        
        logger.info(f"Structure exported to {filename}")