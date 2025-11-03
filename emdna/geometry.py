import torch
from typing import Tuple
from emdna.config import device, dtype

class GeometricTransformations:
    """Handle coordinate transformations and geometric operations"""
    
    @staticmethod
    def euler_zyz_to_matrix(alpha: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        """Convert ZYZ Euler angles to rotation matrix"""
        ca, sa = torch.cos(alpha), torch.sin(alpha)
        cb, sb = torch.cos(beta), torch.sin(beta)
        cg, sg = torch.cos(gamma), torch.sin(gamma)
        
        R = torch.zeros((3, 3), dtype=dtype, device=device)
        R[0, 0] = ca*cb*cg - sa*sg
        R[0, 1] = -ca*cb*sg - sa*cg
        R[0, 2] = ca*sb
        R[1, 0] = sa*cb*cg + ca*sg
        R[1, 1] = -sa*cb*sg + ca*cg
        R[1, 2] = sa*sb
        R[2, 0] = -sb*cg
        R[2, 1] = sb*sg
        R[2, 2] = cb
        
        return R
    
    @staticmethod
    def compute_lambda_vectors(params: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Lambda vectors for geometric transformations"""
        # Extract angular parameters (first 3 components)
        tilt, roll, twist = params[0], params[1], params[2]
        
        # Compute rotation matrix from Euler angles
        R = GeometricTransformations.euler_zyz_to_matrix(twist, roll, tilt)
        
        # Lambda vectors are columns of the rotation matrix
        lambda1 = R[:, 0]
        lambda2 = R[:, 1]
        lambda3 = R[:, 2]
        
        return lambda1, lambda2, lambda3
    
    @staticmethod
    def compute_xi_matrix(params: torch.Tensor) -> torch.Tensor:
        """Compute Xi matrix for infinitesimal transformations"""
        tilt, roll, twist = params[0], params[1], params[2]
        
        # Xi matrix relates angular velocities to parameter derivatives
        Xi = torch.zeros((3, 3), dtype=dtype, device=device)
        
        ct, st = torch.cos(tilt), torch.sin(tilt)
        cr, sr = torch.cos(roll), torch.sin(roll)
        
        Xi[0, 0] = -st * sr
        Xi[0, 1] = ct
        Xi[0, 2] = 0
        Xi[1, 0] = st * cr
        Xi[1, 1] = sr
        Xi[1, 2] = 0
        Xi[2, 0] = ct
        Xi[2, 1] = 0
        Xi[2, 2] = 1
        
        return Xi
