import torch
from .core import DNAStructure
from scipy.optimize import minimize
from .gpu_utils import GPUManager
from typing import Optional, Dict
import logging

logger = logging.getLogger(__name__)

class EnergyMinimizer:
    """GPU-accelerated energy minimization engine"""
    
    def __init__(self, structure: DNAStructure, device: Optional[torch.device] = None):
        """
        Initialize minimizer
        
        Args:
            structure: DNA structure to minimize
            device: Computation device
        """
        self.structure = structure
        self.device = device or structure.device
        
        # Optimization parameters
        self.max_iterations = 1000
        self.tolerance = 1e-6
        self.learning_rate = 0.01
        
        # History tracking
        self.energy_history = []
        self.gradient_history = []
    
    def minimize_torch(self, method: str = "adam") -> Dict:
        """
        Minimize energy using PyTorch optimizers (GPU-accelerated)
        
        Args:
            method: Optimization method ('adam', 'sgd', 'lbfgs')
        
        Returns:
            Optimization results dictionary
        """
        # Convert step parameters to requires_grad
        params = self.structure.step_params.requires_grad_(True)
        
        # Select optimizer
        if method == "adam":
            optimizer = torch.optim.Adam([params], lr=self.learning_rate)
        elif method == "sgd":
            optimizer = torch.optim.SGD([params], lr=self.learning_rate, momentum=0.9)
        elif method == "lbfgs":
            optimizer = torch.optim.LBFGS([params], lr=self.learning_rate)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        logger.info(f"Starting {method.upper()} optimization on {self.device}")
        
        # Optimization loop
        for iteration in range(self.max_iterations):
            def closure():
                optimizer.zero_grad()
                self.structure.update_structure()
                energy = self.structure.compute_energy()
                energy.backward()
                return energy
            
            # Step
            if method == "lbfgs":
                energy = optimizer.step(closure)
            else:
                optimizer.zero_grad()
                self.structure.update_structure()
                energy = self.structure.compute_energy()
                energy.backward()
                optimizer.step()
            
            # Track progress
            self.energy_history.append(energy.item())
            
            # Check convergence
            if iteration > 0:
                energy_change = abs(self.energy_history[-1] - self.energy_history[-2])
                if energy_change < self.tolerance:
                    logger.info(f"Converged at iteration {iteration}")
                    break
            
            # Log progress
            if iteration % 100 == 0:
                logger.info(f"Iteration {iteration}: Energy = {energy.item():.6f}")
        
        # Prepare results
        results = {
            "final_energy": self.energy_history[-1],
            "iterations": iteration + 1,
            "converged": iteration < self.max_iterations - 1,
            "energy_history": self.energy_history,
            "final_structure": {
                "positions": self.structure.positions.cpu().numpy(),
                "orientations": self.structure.orientations.cpu().numpy(),
                "step_params": self.structure.step_params.cpu().numpy()
            }
        }
        
        return results
    
    def minimize_scipy(self) -> Dict:
        """
        Minimize energy using SciPy optimizers (CPU-based but robust)
        
        Returns:
            Optimization results dictionary
        """
        # Convert to CPU for scipy
        initial_params = self.structure.step_params.cpu().numpy().flatten()
        
        def objective(params_flat):
            # Reshape and update structure
            params = params_flat.reshape(self.structure.n_bp - 1, 6)
            self.structure.step_params = torch.from_numpy(params).to(self.device)
            self.structure.update_structure()
            
            # Compute energy
            energy = self.structure.compute_energy()
            return energy.cpu().numpy()
        
        def gradient(params_flat):
            # Use PyTorch autograd for gradient
            params = torch.from_numpy(params_flat.reshape(self.structure.n_bp - 1, 6)).to(self.device)
            params.requires_grad_(True)
            
            self.structure.step_params = params
            self.structure.update_structure()
            energy = self.structure.compute_energy()
            energy.backward()
            
            return params.grad.cpu().numpy().flatten()
        
        logger.info("Starting SciPy L-BFGS-B optimization")
        
        # Run optimization
        result = minimize(
            objective,
            initial_params,
            method='L-BFGS-B',
            jac=gradient,
            options={
                'maxiter': self.max_iterations,
                'ftol': self.tolerance,
                'disp': True
            }
        )
        
        # Update structure with optimal parameters
        optimal_params = result.x.reshape(self.structure.n_bp - 1, 6)
        self.structure.step_params = torch.from_numpy(optimal_params).to(self.device)
        self.structure.update_structure()
        
        # Prepare results
        results = {
            "final_energy": result.fun,
            "iterations": result.nit,
            "converged": result.success,
            "message": result.message,
            "final_structure": {
                "positions": self.structure.positions.cpu().numpy(),
                "orientations": self.structure.orientations.cpu().numpy(),
                "step_params": self.structure.step_params.cpu().numpy()
            }
        }
        
        return results