import torch
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict

from emdna.config import device, dtype
from emdna.dna_model import TetramerDNAModel
from emdna.constraints import BoundaryCondition, ConstraintMethod, DNAConstraints

from emdna.protein_binding.config import CollectionType, ProteinBindingConfig

class ProteinBindingRamp:
    """Generates interpolated step parameters between base and protein configurations"""
    
    def __init__(self, 
                 base_params: np.ndarray,
                 protein_params: np.ndarray):
        """
        Parameters
        ----------
        base_params : np.ndarray
            Base DNA step parameters (n_steps, 6)
        protein_params : np.ndarray
            Protein-bound DNA step parameters (n_steps, 6)
        """
        self.base_params = base_params
        self.protein_params = protein_params
        
        assert base_params.shape == protein_params.shape, \
            "Base and protein parameters must have same shape"
    
    def generate_step_parameters(self, ramp_value: float) -> np.ndarray:
        """
        Generate interpolated step parameters at given ramp value.
        
        Parameters
        ----------
        ramp_value : float
            Interpolation parameter [0, 1]. 
            0 = base configuration, 1 = protein configuration
            
        Returns
        -------
        params : np.ndarray
            Interpolated step parameters (n_steps, 6)
        """
        c1 = 1.0 - ramp_value
        c2 = ramp_value
        
        return c1 * self.base_params + c2 * self.protein_params


class RampMinimizer:
    """Base class for protein binding ramp minimization"""
    
    def __init__(self, 
                 config: ProteinBindingConfig,
                 model: TetramerDNAModel,
                 use_gpu: bool = True):
        """
        Parameters
        ----------
        config : ProteinBindingConfig
            Configuration for binding ramp
        model : TetramerDNAModel
            DNA model with force constants and parameters
        use_gpu : bool
            Use GPU acceleration
        """
        self.config = config
        self.model = model
        self.use_gpu = use_gpu and torch.cuda.is_available()
        
        # Setup output
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # Results storage
        self.energies = []
        self.grad_norms = []
        self.iterations = []
        self.return_codes = []
        self.intermediate_configs = []
    
    def setup_frozen_domains(self) -> List[Tuple[int, int]]:
        """
        Setup frozen domains including base frozen domains and protein binding sites.
        
        Returns
        -------
        frozen_domains : List[Tuple[int, int]]
            List of (start, end) indices for frozen domains
        """
        frozen_domains = self.config.base_frozen_domains.copy()
        
        # Add protein binding sites as frozen domains
        n_protein_steps = len(self.config.protein_params)
        for binding_idx in self.config.protein_binding_sites:
            frozen_domains.append((
                binding_idx,
                binding_idx + n_protein_steps - 1
            ))
        
        return frozen_domains
    
    def create_binding_ramps(self) -> List[ProteinBindingRamp]:
        """
        Create ProteinBindingRamp objects for each binding site.
        
        Returns
        -------
        ramps : List[ProteinBindingRamp]
            Binding ramp for each protein
        """
        n_protein_steps = len(self.config.protein_params)
        ramps = []
        
        for binding_idx in self.config.protein_binding_sites:
            # Extract base parameters at binding site
            base_binding_params = self.config.base_params[
                binding_idx:binding_idx + n_protein_steps
            ]
            
            # Create ramp
            ramp = ProteinBindingRamp(
                base_params=base_binding_params,
                protein_params=self.config.protein_params
            )
            ramps.append(ramp)
        
        return ramps
    
    def create_frozen_mask(self, n_steps: int, frozen_domains: List[Tuple[int, int]]) -> torch.Tensor:
        """
        Create boolean mask for frozen steps.
        
        Parameters
        ----------
        n_steps : int
            Total number of base pair steps
        frozen_domains : List[Tuple[int, int]]
            List of (start, end) frozen domains
            
        Returns
        -------
        mask : torch.Tensor
            Boolean mask (n_steps * 6,) with True for frozen DOFs
        """
        mask = torch.zeros(n_steps * 6, dtype=torch.bool, device=device)
        
        for start, end in frozen_domains:
            # Each step has 6 DOFs
            start_dof = start * 6
            end_dof = (end + 1) * 6
            mask[start_dof:end_dof] = True
        
        return mask
    
    def apply_ramp_parameters(self,
                              current_params: np.ndarray,
                              ramps: List[ProteinBindingRamp],
                              ramp_value: float) -> np.ndarray:
        """
        Apply ramped protein parameters to current configuration.
        
        Parameters
        ----------
        current_params : np.ndarray
            Current step parameters (n_steps, 6)
        ramps : List[ProteinBindingRamp]
            Binding ramps for each protein
        ramp_value : float
            Current ramp value [0, 1]
            
        Returns
        -------
        updated_params : np.ndarray
            Parameters with protein binding applied
        """
        params = current_params.copy()
        
        # Apply each protein ramp
        for binding_idx, ramp in zip(self.config.protein_binding_sites, ramps):
            ramped_params = ramp.generate_step_parameters(ramp_value)
            n_protein_steps = len(ramped_params)
            params[binding_idx:binding_idx + n_protein_steps] = ramped_params
        
        return params
    
    def save_results(self):
        """Save optimization results to files"""
        # Statistics file
        stats_file = self.output_dir / "protein_binding_stats.txt"
        with open(stats_file, 'w') as f:
            f.write(f"{'ENERGY':>15} {'GRAD_NORM':>15} {'ITERATIONS':>15} {'CODE':>15}\n")
            for E, grad, iters, code in zip(self.energies, self.grad_norms, 
                                           self.iterations, self.return_codes):
                f.write(f"{E:>15.6f} {grad:>15.6e} {iters:>15d} {code:>15s}\n")
        
        # Final configuration
        if len(self.intermediate_configs) > 0:
            final_params = self.intermediate_configs[-1]
            final_file = self.output_dir / "protein_binding_final.npy"
            np.save(final_file, final_params)
            
            # Also save as text
            final_txt = self.output_dir / "protein_binding_final.txt"
            np.savetxt(final_txt, final_params, 
                      header="shift slide rise tilt roll twist",
                      fmt="%.6f")
        
        # All intermediate configurations
        if self.config.save_intermediate and len(self.intermediate_configs) > 0:
            all_configs_file = self.output_dir / "protein_binding_trajectory.npy"
            np.save(all_configs_file, np.array(self.intermediate_configs))
    
    def binding_ramp_minimization(self) -> bool:
        """
        Perform binding ramp minimization.
        Must be implemented by subclasses.
        
        Returns
        -------
        success : bool
            True if minimization successful
        """
        raise NotImplementedError("Subclasses must implement this method")


class RampMinimizerClamped(RampMinimizer):
    """EEDR (Clamped) boundary condition ramp minimization"""
    
    def binding_ramp_minimization(self) -> bool:
        """
        Perform EEDR binding ramp minimization.
        
        Returns
        -------
        success : bool
            True if successful
        """
        print("\n=== EEDR Protein Binding Ramp Minimization ===\n")
        print(f"Number of proteins: {len(self.config.protein_binding_sites)}")
        print(f"Binding sites: {self.config.protein_binding_sites}")
        print(f"Ramp sampling: {self.config.ramp_sampling}")
        print(f"Base sequence: {self.config.base_sequence}\n")
        
        # Setup
        frozen_domains = self.setup_frozen_domains()
        ramps = self.create_binding_ramps()
        n_steps = len(self.config.base_params)
        
        # Current configuration starts as base
        current_params = self.config.base_params.copy()
        
        # Ramp loop
        delta = 1.0 / self.config.ramp_sampling
        
        for i in range(self.config.ramp_sampling):
            ramp_value = delta * (i + 1)
            
            # Generate guess parameters with ramped protein binding
            guess_params = self.apply_ramp_parameters(
                current_params, ramps, ramp_value
            )
            
            # Flatten to 1D for optimization
            w0 = torch.tensor(guess_params.flatten(), 
                            device=device, dtype=dtype)
            
            # Create constraints
            constraints = DNAConstraints(
                constraint_method=ConstraintMethod.PENALTY,
                frozen_steps=[],  # Handled by mask instead
            )
            
            # Create frozen mask
            frozen_mask = self.create_frozen_mask(n_steps, frozen_domains)
            
            # Progress indicator
            print(f"  Step {i+1:4d} / {self.config.ramp_sampling:4d}", end='\r')
            
            # Optimize with CLAMPED boundary condition
            try:
                optimized_params, final_energy, elapsed_time, n_iter = \
                    self.model.optimize_cg_torch(
                        sequence=self.config.base_sequence,
                        boundary=BoundaryCondition.CLAMPED,
                        constraints=constraints,
                        max_iter=500
                    )
                
                # Compute gradient norm (approximation)
                with torch.no_grad():
                    K, w0_full = self.model.build_system_matrices(self.config.base_sequence)
                    w_tensor = torch.tensor(optimized_params, device=device, dtype=dtype)
                    grad = torch.matmul(K, w_tensor - w0_full)
                    grad_norm = torch.norm(grad).item()
                
                # Store results
                self.energies.append(final_energy)
                self.grad_norms.append(grad_norm)
                self.iterations.append(n_iter)
                self.return_codes.append("SUCCESS")
                
                # Update current configuration
                current_params = optimized_params.reshape(-1, 6)
                self.intermediate_configs.append(current_params.copy())
                
            except Exception as e:
                print(f"\n!!! Optimization failed at step {i+1}: {e} !!!")
                self.return_codes.append("FAILED")
                return False
        
        print("\n\nBinding ramp minimization completed successfully!\n")
        self.save_results()
        return True


class RampMinimizerPulling(RampMinimizer):
    """Pulling force boundary condition ramp minimization"""
    
    def binding_ramp_minimization(self) -> bool:
        """
        Perform pulling force binding ramp minimization.
        
        Returns
        -------
        success : bool
            True if successful
        """
        print("\n=== Pulling Force Protein Binding Ramp Minimization ===\n")
        print(f"Number of proteins: {len(self.config.protein_binding_sites)}")
        print(f"Binding sites: {self.config.protein_binding_sites}")
        print(f"Pulling force: {self.config.pulling_force} pN")
        print(f"Ramp sampling: {self.config.ramp_sampling}")
        print(f"Base sequence: {self.config.base_sequence}\n")
        
        # Setup
        frozen_domains = self.setup_frozen_domains()
        ramps = self.create_binding_ramps()
        n_steps = len(self.config.base_params)
        
        # Current configuration
        current_params = self.config.base_params.copy()
        
        # Ramp loop
        delta = 1.0 / self.config.ramp_sampling
        
        for i in range(self.config.ramp_sampling):
            ramp_value = delta * (i + 1)
            
            # Generate guess with ramped protein binding
            guess_params = self.apply_ramp_parameters(
                current_params, ramps, ramp_value
            )
            
            # Flatten to 1D
            w0 = torch.tensor(guess_params.flatten(),
                            device=device, dtype=dtype)
            
            # Create constraints with pulling force
            constraints = DNAConstraints(
                constraint_method=ConstraintMethod.PENALTY,
                force=self.config.pulling_force,
                frozen_steps=[],  # Handled by mask
            )
            
            # Create frozen mask
            frozen_mask = self.create_frozen_mask(n_steps, frozen_domains)
            
            # Progress indicator
            print(f"  Step {i+1:4d} / {self.config.ramp_sampling:4d}", end='\r')
            
            # Optimize with PULLING boundary condition
            try:
                optimized_params, final_energy, elapsed_time, n_iter = \
                    self.model.optimize_cg_torch(
                        sequence=self.config.base_sequence,
                        boundary=BoundaryCondition.PULLING,
                        constraints=constraints,
                        max_iter=500
                    )
                
                # Compute gradient norm
                with torch.no_grad():
                    K, w0_full = self.model.build_system_matrices(self.config.base_sequence)
                    w_tensor = torch.tensor(optimized_params, device=device, dtype=dtype)
                    grad = torch.matmul(K, w_tensor - w0_full)
                    grad_norm = torch.norm(grad).item()
                
                # Store results
                self.energies.append(final_energy)
                self.grad_norms.append(grad_norm)
                self.iterations.append(n_iter)
                self.return_codes.append("SUCCESS")
                
                # Update current configuration
                current_params = optimized_params.reshape(-1, 6)
                self.intermediate_configs.append(current_params.copy())
                
            except Exception as e:
                print(f"\n!!! Optimization failed at step {i+1}: {e} !!!")
                self.return_codes.append("FAILED")
                return False
        
        print("\n\nPulling force binding ramp minimization completed!\n")
        self.save_results()
        return True


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def create_protein_binding_minimizer(
    config: ProteinBindingConfig,
    model: TetramerDNAModel,
    use_gpu: bool = True
) -> RampMinimizer:
    """
    Factory function to create appropriate ramp minimizer.
    
    Parameters
    ----------
    config : ProteinBindingConfig
        Configuration
    model : TetramerDNAModel
        DNA model
    use_gpu : bool
        Use GPU acceleration
        
    Returns
    -------
    minimizer : RampMinimizer
        Appropriate minimizer for collection type
    """
    if config.collection_type == CollectionType.CLAMPED:
        return RampMinimizerClamped(config, model, use_gpu)
    elif config.collection_type == CollectionType.PULLING:
        return RampMinimizerPulling(config, model, use_gpu)
    else:
        raise ValueError(f"Unknown collection type: {config.collection_type}")


def load_config_from_file(filepath: str) -> ProteinBindingConfig:
    """
    Load protein binding configuration from file.
    
    File format (key=value):
        collection_type = EEDR | pulling
        pulling_force = {x,y,z}
        base_sequence = ACGT...
        base_params_file = path/to/params.txt
        protein_params_file = path/to/protein_params.txt
        protein_binding_sites = {i1, i2, ...}
        binding_ramp_sampling = N
        base_frozen_domains = {n1:m1, n2:m2, ...}
    
    Parameters
    ----------
    filepath : str
        Path to configuration file
        
    Returns
    -------
    config : ProteinBindingConfig
        Loaded configuration
    """
    config_dict = {}
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            if '=' in line:
                key, value = line.split('=', 1)
                config_dict[key.strip()] = value.strip()
    
    # Parse collection type
    coll_type_str = config_dict.get('collection_type', 'EEDR')
    if coll_type_str == 'EEDR':
        collection_type = CollectionType.CLAMPED
    elif coll_type_str == 'pulling':
        collection_type = CollectionType.PULLING
    else:
        raise ValueError(f"Unknown collection type: {coll_type_str}")
    
    # Parse pulling force
    pulling_force = np.zeros(3)
    if 'pulling_force' in config_dict:
        force_str = config_dict['pulling_force'].strip('{}')
        pulling_force = np.array([float(x) for x in force_str.split(',')])
    
    # Load parameters
    base_params = None
    if 'base_params_file' in config_dict:
        base_params = np.loadtxt(config_dict['base_params_file'])
    
    protein_params = None
    if 'protein_params_file' in config_dict:
        protein_params = np.loadtxt(config_dict['protein_params_file'])
    
    # Parse binding sites
    binding_sites = []
    if 'protein_binding_sites' in config_dict:
        sites_str = config_dict['protein_binding_sites'].strip('{}')
        binding_sites = [int(x) - 1 for x in sites_str.split(',')]  # Convert to 0-indexed
    
    # Parse frozen domains
    frozen_domains = []
    if 'base_frozen_domains' in config_dict:
        domains_str = config_dict['base_frozen_domains'].strip('{}')
        if domains_str:
            for domain in domains_str.split(','):
                start, end = domain.split(':')
                frozen_domains.append((int(start), int(end)))
    
    # Create config
    config = ProteinBindingConfig(
        collection_type=collection_type,
        base_sequence=config_dict.get('base_sequence', ''),
        base_params=base_params,
        protein_params=protein_params,
        protein_binding_sites=binding_sites,
        pulling_force=pulling_force,
        ramp_sampling=int(config_dict.get('binding_ramp_sampling', 100)),
        base_frozen_domains=frozen_domains,
        output_dir=Path(config_dict.get('output_dir', '.')),
        save_intermediate=config_dict.get('save_intermediate', 'true').lower() == 'true'
    )
    
    return config