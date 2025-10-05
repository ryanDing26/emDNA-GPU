# =====================================================================
# Multi-GPU Support
# =====================================================================
import torch
from typing import List, Callable

class MultiGPUManager:
    """Manages computation across multiple GPUs"""
    
    def __init__(self):
        self.n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.devices = [torch.device(f'cuda:{i}') for i in range(self.n_gpus)]
        
    def distribute_computation(self, dna_structures: List, 
                             computation_fn: Callable) -> List:
        """
        Distribute computation across multiple GPUs
        
        Args:
            dna_structures: List of DNA structures to process
            computation_fn: Function to apply to each structure
            
        Returns:
            List of results
        """
        if self.n_gpus <= 1:
            # Single GPU or CPU
            return [computation_fn(s) for s in dna_structures]
        
        # Distribute across GPUs
        results = []
        n_per_gpu = len(dna_structures) // self.n_gpus + 1
        
        for i in range(self.n_gpus):
            start_idx = i * n_per_gpu
            end_idx = min((i + 1) * n_per_gpu, len(dna_structures))
            
            if start_idx >= len(dna_structures):
                break
            
            # Move structures to GPU i
            gpu_structures = []
            for j in range(start_idx, end_idx):
                s = dna_structures[j]
                s.device = self.devices[i]
                s.positions = s.positions.to(self.devices[i])
                s.orientations = s.orientations.to(self.devices[i])
                s.step_params = s.step_params.to(self.devices[i])
                gpu_structures.append(s)
            
            # Compute on GPU i
            gpu_results = [computation_fn(s) for s in gpu_structures]
            results.extend(gpu_results)
        
        return results