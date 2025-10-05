# =====================================================================
# Monte Carlo Sampling
# =====================================================================
import torch
from typing import Dict, List

class MonteCarloSampler:
    """Monte Carlo sampling for DNA conformations"""
    
    def __init__(self, structure, temperature: float = 298):
        self.structure = structure
        self.T = temperature
        self.kT = 0.592  # kcal/mol at 298K
        
        # Statistics
        self.accepted = 0
        self.rejected = 0
        
    def metropolis_step(self, step_size: float = 1.0) -> bool:
        """
        Perform one Metropolis Monte Carlo step
        
        Args:
            step_size: Size of random perturbation
            
        Returns:
            True if move accepted, False otherwise
        """
        # Store current state
        old_params = self.structure.step_params.clone()
        old_energy = self.structure.compute_energy()
        
        # Random perturbation
        perturbation = torch.randn_like(self.structure.step_params) * step_size
        self.structure.step_params = old_params + perturbation
        self.structure.update_structure()
        
        # Compute new energy
        new_energy = self.structure.compute_energy()
        delta_E = new_energy - old_energy
        
        # Metropolis criterion
        if delta_E < 0:
            # Accept downhill moves
            self.accepted += 1
            return True
        else:
            # Accept uphill moves with probability
            prob = torch.exp(-delta_E / self.kT)
            if torch.rand(1).item() < prob:
                self.accepted += 1
                return True
            else:
                # Reject move
                self.structure.step_params = old_params
                self.structure.update_structure()
                self.rejected += 1
                return False
    
    def run_sampling(self, n_steps: int = 10000, 
                    save_interval: int = 100) -> Dict:
        """
        Run Monte Carlo sampling
        
        Args:
            n_steps: Number of MC steps
            save_interval: Save configuration every N steps
            
        Returns:
            Sampling results
        """
        configurations = []
        energies = []
        
        # Adaptive step size
        step_size = 1.0
        target_acceptance = 0.5
        
        for step in range(n_steps):
            # MC step
            accepted = self.metropolis_step(step_size)
            
            # Save configuration
            if step % save_interval == 0:
                configurations.append(self.structure.step_params.clone())
                energy = self.structure.compute_energy()
                energies.append(energy.item())
                
                # Adjust step size
                acceptance_rate = self.accepted / (self.accepted + self.rejected + 1e-10)
                if acceptance_rate < target_acceptance:
                    step_size *= 0.95
                else:
                    step_size *= 1.05
                
                if step % 1000 == 0:
                    print(f"Step {step}: Energy = {energy.item():.3f}, "
                          f"Acceptance = {acceptance_rate:.3f}")
        
        return {
            "configurations": configurations,
            "energies": energies,
            "acceptance_rate": self.accepted / (self.accepted + self.rejected)
        }
    
# =====================================================================
# Parallel Tempering
# =====================================================================

class ParallelTempering:
    """Parallel tempering for enhanced sampling"""
    
    def __init__(self, base_structure, temperatures: List[float], device=None):
        """
        Initialize parallel tempering
        
        Args:
            base_structure: Template DNA structure
            temperatures: List of temperatures for replicas
        """
        self.temperatures = torch.tensor(temperatures, device=device)
        self.n_replicas = len(temperatures)
        self.device = device or torch.device('cpu')
        
        # Create replicas
        self.replicas = []
        for T in temperatures:
            replica = type(base_structure)(
                n_bp=base_structure.n_bp,
                sequence=base_structure.sequence,
                device=self.device
            )
            replica.step_params = base_structure.step_params.clone()
            self.replicas.append(replica)
        
        # Statistics
        self.exchange_attempts = 0
        self.exchange_accepted = 0
        
    def attempt_exchange(self, i: int, j: int) -> bool:
        """
        Attempt replica exchange between replicas i and j
        
        Args:
            i, j: Replica indices
            
        Returns:
            True if exchange accepted
        """
        # Compute energies
        E_i = self.replicas[i].compute_energy()
        E_j = self.replicas[j].compute_energy()
        
        # Compute exchange probability
        beta_i = 1.0 / (0.592 * self.temperatures[i])  # 1/kT
        beta_j = 1.0 / (0.592 * self.temperatures[j])
        
        delta = (beta_j - beta_i) * (E_i - E_j)
        
        # Metropolis criterion
        if delta < 0 or torch.rand(1).item() < torch.exp(-delta).item():
            # Exchange configurations
            temp_params = self.replicas[i].step_params.clone()
            self.replicas[i].step_params = self.replicas[j].step_params.clone()
            self.replicas[j].step_params = temp_params
            
            self.exchange_accepted += 1
            return True
        
        return False
    
    def run(self, n_steps: int = 10000, exchange_interval: int = 100):
        """
        Run parallel tempering simulation
        
        Args:
            n_steps: Number of simulation steps
            exchange_interval: Steps between exchange attempts
            
        Returns:
            Simulation results
        """
        # Create MC samplers for each replica
        samplers = [
            MonteCarloSampler(replica, T)
            for replica, T in zip(self.replicas, self.temperatures.cpu().numpy())
        ]
        
        energies_history = [[] for _ in range(self.n_replicas)]
        
        for step in range(n_steps):
            # MC moves for all replicas
            for i, sampler in enumerate(samplers):
                sampler.metropolis_step()
                
                if step % 100 == 0:
                    energy = self.replicas[i].compute_energy()
                    energies_history[i].append(energy.item())
            
            # Attempt exchanges
            if step % exchange_interval == 0 and step > 0:
                # Random pair for exchange
                i = np.random.randint(0, self.n_replicas - 1)
                j = i + 1
                
                self.exchange_attempts += 1
                self.attempt_exchange(i, j)
            
            # Progress report
            if step % 1000 == 0:
                exchange_rate = self.exchange_accepted / (self.exchange_attempts + 1e-10)
                print(f"Step {step}: Exchange rate = {exchange_rate:.3f}")
        
        return {
            "replicas": self.replicas,
            "energies": energies_history,
            "exchange_rate": self.exchange_accepted / self.exchange_attempts
        }