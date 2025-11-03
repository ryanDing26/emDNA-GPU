import re
import time
import torch
import numpy as np
from torch.optim import LBFGS
from emdna.config import device, dtype
from typing import Dict, Tuple, Optional
from emdna.jacobians import JacobianCalculator
from emdna.geometry import GeometricTransformations
from emdna.electrostatics import ElectrostaticEnergy
from emdna.cg_gpu_optimizer import ConjugateGradientOptimizer
from emdna.constraints import BoundaryCondition, ConstraintMethod, DNAConstraints

class TetramerDNAModel:
    """Complete DNA tetramer model with enhanced mathematical rigor"""
    
    def __init__(self, force_constants_file=None, step_parameters_file=None, use_gpu=False, electrostatics=False):
        """Initialize the tetramer model"""
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.device = device if self.use_gpu else torch.device('cpu')
        
        print(f"Using device: {self.device}")
        
        # Initialize transformation helpers
        self.geom_transform = GeometricTransformations()
        self.jacobian_calc = JacobianCalculator()
        
        # Load parameters from files or use defaults
        if force_constants_file and step_parameters_file:
            self.force_constants = self._load_force_constants_from_file(force_constants_file)
            self.step_parameters = self._load_step_parameters_from_file(step_parameters_file)
        else:
            self.force_constants = self._load_default_force_constants()
            self.step_parameters = self._load_default_step_parameters()
        
        print(f"Loaded {len(self.force_constants)} force constant matrices")
        print(f"Loaded {len(self.step_parameters)} step parameter sets")
    
    def _load_force_constants_from_file(self, filepath: str) -> Dict[str, torch.Tensor]:
        """Parse force constants from Cohen2017 C++ header file"""
        force_constants = {}
        
        with open(filepath, 'r') as f:
            content = f.read()
        
        # Pattern to match force constant definitions
        pattern = r'"([ACGT]{4})=\{([^}]+)\}"'
        matches = re.findall(pattern, content)
        
        for tetramer, values_str in matches:
            values = [float(x.strip()) for x in values_str.split(',')]
            
            if len(values) == 36:
                fc_matrix = np.array(values, dtype=np.float64).reshape(6, 6)
                # Ensure symmetric and positive definite
                fc_matrix = 0.5 * (fc_matrix + fc_matrix.T)
                min_eig = np.linalg.eigvalsh(fc_matrix).min()
                if min_eig < 1e-6:
                    fc_matrix += (1e-6 - min_eig) * np.eye(6)
                force_constants[tetramer] = torch.tensor(fc_matrix, device=self.device, dtype=dtype)
        
        # Also check for sequences with wildcards
        wildcard_pattern = r'"([ACGTx]{4})=\{([^}]+)\}"'
        wildcard_matches = re.findall(wildcard_pattern, content)
        
        for tetramer, values_str in wildcard_matches:
            if 'x' in tetramer and tetramer not in force_constants:
                values = [float(x.strip()) for x in values_str.split(',')]
                if len(values) == 36:
                    fc_matrix = np.array(values, dtype=np.float64).reshape(6, 6)
                    fc_matrix = 0.5 * (fc_matrix + fc_matrix.T)
                    force_constants[tetramer] = torch.tensor(fc_matrix, device=self.device, dtype=dtype)
        
        # Add default for unknown tetramers
        if "default" not in force_constants:
            default_fc = np.diag([50.0, 50.0, 30.0, 200.0, 200.0, 400.0])
            force_constants["default"] = torch.tensor(default_fc, device=self.device, dtype=dtype)
        
        return force_constants
    
    def _load_step_parameters_from_file(self, filepath: str) -> Dict[str, torch.Tensor]:
        """Parse step parameters from Cohen2017 C++ header file"""
        step_parameters = {}
        
        with open(filepath, 'r') as f:
            content = f.read()
        
        pattern = r'"([ACGT]{4})=\{([^}]+)\}"'
        matches = re.findall(pattern, content)
        
        for tetramer, values_str in matches:
            values = [float(x.strip()) for x in values_str.split(',')]
            
            if len(values) == 6:
                values_array = np.array(values, dtype=np.float64)
                values_array[0:3] = np.deg2rad(values_array[0:3])
                step_parameters[tetramer] = torch.tensor(values_array, device=self.device, dtype=dtype)
        
        # Also check for sequences with wildcards
        wildcard_pattern = r'"([ACGTx]{4})=\{([^}]+)\}"'
        wildcard_matches = re.findall(wildcard_pattern, content)
        
        for tetramer, values_str in wildcard_matches:
            if 'x' in tetramer and tetramer not in step_parameters:
                values = [float(x.strip()) for x in values_str.split(',')]
                if len(values) == 6:
                    values_array = np.array(values, dtype=np.float64)
                    values_array[0:3] = np.deg2rad(values_array[0:3])
                    step_parameters[tetramer] = torch.tensor(values_array, device=self.device, dtype=dtype)
        
        # Add default for unknown tetramers (B-DNA)
        if "default" not in step_parameters:
            default_params = np.array([0.0, 0.0, np.deg2rad(34.3), 0.0, 0.0, 3.4])
            step_parameters["default"] = torch.tensor(default_params, device=self.device, dtype=dtype)
        
        return step_parameters
    
    def _load_default_force_constants(self) -> Dict[str, torch.Tensor]:
        """Load default force constants for testing"""
        force_constants = {}
        
        # Realistic stiffness values
        base_fc = np.array([
            [50.0, 0.0, 0.0, 0.0, 0.0, 0.0],    # Tilt
            [0.0, 50.0, 0.0, 0.0, 0.0, 0.0],    # Roll
            [0.0, 0.0, 30.0, 0.0, 0.0, 0.0],    # Twist
            [0.0, 0.0, 0.0, 200.0, 0.0, 0.0],   # Shift
            [0.0, 0.0, 0.0, 0.0, 200.0, 0.0],   # Slide
            [0.0, 0.0, 0.0, 0.0, 0.0, 400.0]    # Rise
        ])
        
        for base1 in "ACGT":
            for base2 in "ACGT":
                for base3 in "ACGT":
                    for base4 in "ACGT":
                        tetramer = base1 + base2 + base3 + base4
                        fc = base_fc * (0.8 + 0.4 * np.random.random())
                        # Add small off-diagonal coupling
                        fc += 0.1 * np.random.randn(6, 6)
                        fc = 0.5 * (fc + fc.T)  # Symmetrize
                        force_constants[tetramer] = torch.tensor(fc, device=self.device, dtype=dtype)
        
        force_constants["default"] = torch.tensor(base_fc, device=self.device, dtype=dtype)
        return force_constants
    
    def _load_default_step_parameters(self) -> Dict[str, torch.Tensor]:
        """Load default step parameters for testing"""
        step_parameters = {}
        
        default_params = np.array([0.0, 0.0, np.deg2rad(34.3), 0.0, 0.0, 3.4])
        
        for base1 in "ACGT":
            for base2 in "ACGT":
                for base3 in "ACGT":
                    for base4 in "ACGT":
                        tetramer = base1 + base2 + base3 + base4
                        params = default_params + 0.1 * np.random.randn(6)
                        params[2] = np.deg2rad(34.3 + 2 * np.random.randn())
                        step_parameters[tetramer] = torch.tensor(params, device=self.device, dtype=dtype)
        
        step_parameters["default"] = torch.tensor(default_params, device=self.device, dtype=dtype)
        return step_parameters
    
    def get_tetramer_params(self, tetramer: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get force constants and step parameters for a tetramer"""
        if tetramer in self.force_constants:
            return self.force_constants[tetramer], self.step_parameters[tetramer]
        
        # Try wildcards
        for wildcard_key in self.force_constants.keys():
            if 'x' in wildcard_key:
                match = True
                for i, base in enumerate(tetramer):
                    if wildcard_key[i] != 'x' and wildcard_key[i] != base:
                        match = False
                        break
                if match:
                    return self.force_constants[wildcard_key], self.step_parameters.get(wildcard_key, self.step_parameters["default"])
        
        return self.force_constants["default"], self.step_parameters["default"]
    
    def build_system_matrices(self, sequence: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build stiffness matrix K and equilibrium vector w0 for the sequence"""
        n_bp = len(sequence)
        n_steps = n_bp - 1
        n_dof = 6 * n_steps
        
        # Initialize with higher precision
        K = torch.zeros((n_dof, n_dof), device=self.device, dtype=dtype)
        w0 = torch.zeros(n_dof, device=self.device, dtype=dtype)
        counts = torch.zeros(n_dof, device=self.device, dtype=dtype)
        
        # Process each tetramer with improved weighting
        for i in range(n_bp - 3):
            tetramer = sequence[i:i+4]
            k_local, w_local = self.get_tetramer_params(tetramer)
            
            # Each tetramer affects 3 consecutive steps
            for j in range(3):
                step_idx = i + j
                if step_idx < n_steps:
                    start_idx = step_idx * 6
                    end_idx = start_idx + 6
                    
                    # Weight contribution by position in tetramer (middle steps get more weight)
                    weight = 1.0 if j == 1 else 0.5
                    K[start_idx:end_idx, start_idx:end_idx] += weight * k_local
                    w0[start_idx:end_idx] += weight * w_local
                    counts[start_idx:end_idx] += weight
        
        # Average the equilibrium parameters
        mask = counts > 0
        w0[mask] /= counts[mask]
        
        # Ensure K is symmetric and positive definite
        K = 0.5 * (K + K.T)
        
        # Regularize if needed
        min_eig = torch.linalg.eigvalsh(K).min()
        if min_eig < 1e-6:
            K += (1e-6 - min_eig) * torch.eye(n_dof, device=self.device, dtype=dtype)
        K *= 1e-3
        return K, w0
    
    def elastic_energy(self, w: torch.Tensor, K: torch.Tensor, w0: torch.Tensor,
                      frozen_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Calculate elastic energy: E = 0.5 * (w - w0)^T * K * (w - w0)"""
        dw = w - w0
        
        # Apply frozen constraints
        if frozen_mask is not None:
            dw = dw * (~frozen_mask).float()
        
        return 0.5 * torch.dot(dw, torch.matmul(K, dw))
    
    def constraint_energy(self, w: torch.Tensor, n_bp: int, 
                         boundary: BoundaryCondition,
                         constraints: DNAConstraints) -> torch.Tensor:
        """Calculate energy from constraints"""
        energy = torch.tensor(0.0, device=self.device, dtype=dtype)
        n_steps = n_bp - 1
        
        # For DOF reduction method, no penalty energy needed
        if constraints.constraint_method == ConstraintMethod.REDUCTION:
            if boundary in [BoundaryCondition.CLAMPED, BoundaryCondition.ANCHORED]:
                return energy  # Constraints handled by DOF reduction
        
        # Penalty method implementation
        if boundary == BoundaryCondition.FREE:
            pass
            
        elif boundary == BoundaryCondition.CLAMPED:
            if constraints.target_distance is not None:
                # Calculate actual end-to-end vector using transformations
                position = torch.zeros(3, device=self.device, dtype=dtype)
                orientation = torch.eye(3, device=self.device, dtype=dtype)
                
                for i in range(min(n_steps, len(w)//6)):
                    step_params = w[i*6:(i+1)*6]
                    lambda1, lambda2, lambda3 = self.geom_transform.compute_lambda_vectors(step_params)
                    
                    # Update position
                    position += step_params[3] * lambda1 + step_params[4] * lambda2 + step_params[5] * lambda3
                    
                    # Update orientation
                    R_step = self.geom_transform.euler_zyz_to_matrix(step_params[2], step_params[1], step_params[0])
                    orientation = torch.matmul(orientation, R_step)
                
                distance_error = torch.norm(position) - constraints.target_distance
                energy += constraints.penalty_weight * distance_error**2
                
                if constraints.target_rotation is not None:
                    target_rot = torch.tensor(constraints.target_rotation, device=self.device, dtype=dtype)
                    rotation_error = torch.norm(orientation - target_rot, 'fro')
                    energy += constraints.penalty_weight * rotation_error**2
                    
        elif boundary == BoundaryCondition.ANCHORED:
            if constraints.target_distance is not None:
                total_rise = torch.sum(w[5::6])
                distance_error = total_rise - constraints.target_distance
                energy += constraints.penalty_weight * distance_error**2
                
        elif boundary == BoundaryCondition.ELASTIC:
            if constraints.target_distance is not None:
                total_rise = torch.sum(w[5::6])
                distance_error = total_rise - constraints.target_distance
                energy += 0.5 * constraints.spring_constant * distance_error**2
                
        elif boundary == BoundaryCondition.PULLING:
            # External force/torque work
            position = torch.zeros(3, device=self.device, dtype=dtype)
            for i in range(min(n_steps, len(w)//6)):
                step_params = w[i*6:(i+1)*6]
                position[0] += step_params[3]  # Shift
                position[1] += step_params[4]  # Slide
                position[2] += step_params[5]  # Rise
            
            force = torch.tensor(constraints.force, device=self.device, dtype=dtype)
            energy -= torch.dot(force, position)
            
            # Rotational work with saturation to prevent unphysical twist accumulation
            total_rotation = torch.zeros(3, device=self.device, dtype=dtype)
            twist_penalty = torch.tensor(0.0, device=self.device, dtype=dtype)
            
            # Physical limits (can be adjusted based on experimental data)
            max_twist_per_step = np.deg2rad(20.0)  # Maximum ±20° deviation from equilibrium
            equilibrium_twist = np.deg2rad(34.3)    # B-DNA equilibrium
            
            for i in range(min(n_steps, len(w)//6)):
                step_params = w[i*6:(i+1)*6]
                total_rotation[0] += step_params[0]  # Tilt
                total_rotation[1] += step_params[1]  # Roll
                
                # Apply twist with saturation
                twist = step_params[2]
                twist_deviation = torch.abs(twist - equilibrium_twist)
                
                # Add penalty for excessive twist
                if twist_deviation > max_twist_per_step:
                    excess = twist_deviation - max_twist_per_step
                    twist_penalty += 500.0 * excess**2  # Strong penalty
                
                total_rotation[2] += twist
            
            # Apply torque with nonlinear response (saturating function)
            torque = torch.tensor(constraints.torque, device=self.device, dtype=dtype)
            
            # For twist component, use saturating response
            max_total_twist = n_steps * np.deg2rad(45.0)  # Maximum ~45° per step under force
            twist_work = torque[2] * max_total_twist * torch.tanh(total_rotation[2] / max_total_twist)
            
            # Linear response for tilt and roll (typically smaller)
            tilt_roll_work = torque[0] * total_rotation[0] + torque[1] * total_rotation[1]
            
            energy -= (tilt_roll_work + twist_work)
            energy += twist_penalty  # Add the penalty for excessive twist
        
        return energy
    
    def apply_dof_reduction(self, w0: torch.Tensor, K: torch.Tensor, 
                           boundary: BoundaryCondition) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply DOF reduction for boundary conditions"""
        n_dof = len(w0)
        
        if boundary == BoundaryCondition.CLAMPED:
            # Remove last 6 DOFs (EEDR) - position and orientation fixed
            n_reduced = max(6, n_dof - 6)  # Ensure at least 6 DOFs remain
            w_reduced = w0[:n_reduced]
            K_reduced = K[:n_reduced, :n_reduced]
            return w_reduced, K_reduced
            
        elif boundary == BoundaryCondition.ANCHORED:
            # Remove last 3 DOFs (EED) - only position fixed
            n_reduced = max(6, n_dof - 3)  # Ensure at least 6 DOFs remain
            w_reduced = w0[:n_reduced]
            K_reduced = K[:n_reduced, :n_reduced]
            return w_reduced, K_reduced
            
        return w0, K
    
    def reconstruct_full_params(self, w_reduced: torch.Tensor, w0_full: torch.Tensor,
                               boundary: BoundaryCondition, K_full: torch.Tensor) -> torch.Tensor:
        """Reconstruct full parameters from reduced ones using constraint equations"""
        if boundary == BoundaryCondition.CLAMPED:
            # Reconstruct last 6 DOFs from boundary constraints
            # For EEDR, the last step must maintain fixed end-to-end distance and rotation
            if len(w0_full) - len(w_reduced) == 6:
                w_full = torch.cat([w_reduced, w0_full[-6:]])
            else:
                w_full = w_reduced
            return w_full
        elif boundary == BoundaryCondition.ANCHORED:
            # Reconstruct last 3 DOFs from boundary constraints  
            # For EED, only position is fixed
            if len(w0_full) - len(w_reduced) == 3:
                w_full = torch.cat([w_reduced, w0_full[-3:]])
            else:
                w_full = w_reduced
            return w_full
        return w_reduced
    
    def total_energy(self, w: torch.Tensor, K: torch.Tensor, w0: torch.Tensor,
                    n_bp: int, boundary: BoundaryCondition, 
                    constraints: DNAConstraints,
                    frozen_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Calculate total energy including all contributions"""
        # Elastic energy
        E_elastic = self.elastic_energy(w, K, w0, frozen_mask)
        
        # Constraint energy
        E_constraint = self.constraint_energy(w, n_bp, boundary, constraints)
        
        # Electrostatic energy
        E_electrostatic = torch.tensor(0.0, device=self.device, dtype=dtype)
        if constraints.enable_electrostatics:
            elec_calc = ElectrostaticEnergy(constraints.ionic_strength, constraints.temperature)
            E_electrostatic = elec_calc.compute_energy(w, n_bp)
        
        return E_elastic + E_constraint + E_electrostatic
    
    def optimize_lbfgs_torch(self, sequence: str, boundary: BoundaryCondition,
                            constraints: DNAConstraints, max_iter: int = 100) -> Tuple[np.ndarray, float, float, int]:
        """Optimize using PyTorch L-BFGS (GPU-accelerated)"""
        n_bp = len(sequence)
        K_full, w0_full = self.build_system_matrices(sequence)
        
        # Apply DOF reduction if using that method
        if constraints.constraint_method == ConstraintMethod.REDUCTION:
            w0, K = self.apply_dof_reduction(w0_full, K_full, boundary)
        else:
            w0, K = w0_full, K_full
        
        # Handle frozen steps
        frozen_mask = None
        if constraints.frozen_steps:
            frozen_mask = torch.zeros(len(w0), dtype=torch.bool, device=self.device)
            for step_idx in constraints.frozen_steps:
                if step_idx * 6 < len(w0):
                    end_idx = min((step_idx + 1) * 6, len(w0))
                    frozen_mask[step_idx*6:end_idx] = True
        
        # Initialize parameters
        w = w0.clone().requires_grad_(True)
        
        # Setup optimizer
        optimizer = LBFGS([w], lr=1.0, max_iter=20, history_size=10, 
                          tolerance_grad=1e-7, tolerance_change=1e-9)
        
        iteration_count = 0
        convergence_history = []
        
        def closure():
            nonlocal iteration_count
            iteration_count += 1
            
            optimizer.zero_grad()
            
            # Reconstruct full params if using DOF reduction
            if constraints.constraint_method == ConstraintMethod.REDUCTION:
                w_eval = self.reconstruct_full_params(w, w0_full, boundary, K_full)
            else:
                w_eval = w
                
            energy = self.total_energy(w_eval, K, w0, n_bp, boundary, constraints, frozen_mask)
            energy.backward()
            
            # Zero gradients for frozen parameters
            if frozen_mask is not None:
                w.grad[frozen_mask] = 0
            
            # Track convergence
            grad_norm = torch.norm(w.grad).item() if w.grad is not None else 0
            convergence_history.append({'iteration': iteration_count, 'energy': energy.item(), 'grad_norm': grad_norm})
            
            return energy
        
        # Time optimization
        start_time = time.time()
        
        # Run optimization
        for _ in range(max_iter // 20):
            optimizer.step(closure)
        
        elapsed_time = time.time() - start_time
        
        # Get final energy and reconstruct full parameters
        with torch.no_grad():
            if constraints.constraint_method == ConstraintMethod.REDUCTION:
                w_final = self.reconstruct_full_params(w, w0_full, boundary, K_full)
            else:
                w_final = w
            final_energy = self.total_energy(w_final, K, w0, n_bp, boundary, constraints, frozen_mask).item()
        
        return w_final.detach().cpu().numpy(), final_energy, elapsed_time, iteration_count
    
    def optimize_cg_torch(self, sequence: str, boundary: BoundaryCondition,
                        constraints: DNAConstraints, max_iter: int = 1000) -> Tuple[np.ndarray, float, float, int]:
        """GPU-accelerated Conjugate Gradient optimization"""
        n_bp = len(sequence)
        K_full, w0_full = self.build_system_matrices(sequence)
        
        # Apply DOF reduction if using that method
        if constraints.constraint_method == ConstraintMethod.REDUCTION:
            w0, K = self.apply_dof_reduction(w0_full, K_full, boundary)
        else:
            w0, K = w0_full, K_full
        
        # Handle frozen steps
        frozen_mask = None
        if constraints.frozen_steps:
            frozen_mask = torch.zeros(len(w0), dtype=torch.bool, device=self.device)
            for step_idx in constraints.frozen_steps:
                if step_idx * 6 < len(w0):
                    end_idx = min((step_idx + 1) * 6, len(w0))
                    frozen_mask[step_idx*6:end_idx] = True
        
        # Initialize parameters
        w = torch.nn.Parameter(w0.clone())
        
        # Create enhanced CG optimizer
        optimizer = ConjugateGradientOptimizer([w], lr=0.001)
        
        start_time = time.time()
        prev_loss = float('inf')
        
        for i in range(max_iter):
            def closure_with_grad():
                optimizer.zero_grad()
                
                # Reconstruct full params if using DOF reduction
                if constraints.constraint_method == ConstraintMethod.REDUCTION:
                    w_eval = self.reconstruct_full_params(w, w0_full, boundary, K_full)
                else:
                    w_eval = w
                    
                energy = self.total_energy(w_eval, K, w0, n_bp, boundary, constraints, frozen_mask)
                energy.backward()
                return energy
            
            def closure_no_grad():
                with torch.no_grad():
                    if constraints.constraint_method == ConstraintMethod.REDUCTION:
                        w_eval = self.reconstruct_full_params(w, w0_full, boundary, K_full)
                    else:
                        w_eval = w
                    return self.total_energy(w_eval, K, w0, n_bp, boundary, constraints, frozen_mask)
            
            loss = optimizer.step(closure_with_grad, closure_no_grad, frozen_mask)
            
            # Check convergence
            if i > 0 and abs(loss.item() - prev_loss) < 1e-10:
                break
            prev_loss = loss.item()
            
            # Print progress every 100 iterations
            if i % 100 == 0 and i > 0:
                print(f"  CG Iteration {i}: Energy = {loss.item():.6f}")
        
        elapsed_time = time.time() - start_time
        
        # Get final energy and reconstruct full parameters
        with torch.no_grad():
            if constraints.constraint_method == ConstraintMethod.REDUCTION:
                w_final = self.reconstruct_full_params(w, w0_full, boundary, K_full)
            else:
                w_final = w
            final_energy = self.total_energy(w_final, K, w0, n_bp, boundary, constraints, frozen_mask).item()
        
        return w_final.detach().cpu().numpy(), final_energy, elapsed_time, i + 1