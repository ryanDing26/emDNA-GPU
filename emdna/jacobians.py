import torch
from emdna.config import device, dtype
from emdna.geometry import GeometricTransformations

class JacobianCalculator:
    """Calculate geometric Jacobians for gradient computation"""
    
    @staticmethod
    def rotation_jacobian(step_params: torch.Tensor) -> torch.Tensor:
        """Compute Jacobian of rotation with respect to step parameters"""
        # Extract parameters
        shift, slide, rise = step_params[3], step_params[4], step_params[5]
        
        # Get Lambda vectors
        lambda1, lambda2, lambda3 = GeometricTransformations.compute_lambda_vectors(step_params)
        
        # Construct displacement vector
        rho = shift * lambda1 + slide * lambda2 + rise * lambda3
        
        # Compute Jacobian matrix
        J = torch.zeros((3, 6), dtype=dtype, device=device)
        
        # Angular derivatives (columns 0-2)
        xi = GeometricTransformations.compute_xi_matrix(step_params)
        for i in range(3):
            J[:, i] = torch.cross(xi[:, i], rho)
        
        # Translational derivatives (columns 3-5)
        J[:, 3] = lambda1
        J[:, 4] = lambda2
        J[:, 5] = lambda3
        
        return J
    
    @staticmethod
    def compute_gradient_transform(w: torch.Tensor, n_steps: int) -> torch.Tensor:
        """Compute transformation matrix for gradient using Jacobians"""
        n_dof = 6 * n_steps
        T = torch.eye(n_dof, dtype=dtype, device=device)
        
        # Add geometric coupling corrections
        for step in range(n_steps - 1):
            start_idx = step * 6
            end_idx = start_idx + 6
            next_idx = end_idx
            
            step_params = w[start_idx:end_idx]
            
            # Add rotation-translation coupling
            J_rot = JacobianCalculator.rotation_jacobian(step_params)
            
            # Update transformation matrix with coupling terms
            # This is a simplified version - full implementation would include all coupling
            coupling_strength = 0.1  # Coupling coefficient
            T[start_idx:end_idx, next_idx:next_idx+3] += coupling_strength * J_rot[:, :3]
        
        return T