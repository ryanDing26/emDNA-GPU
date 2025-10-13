# =====================================================================
# Machine Learning Enhanced Optimization
# =====================================================================
import torch
import torch.nn as nn

class NeuralEnergyPredictor(nn.Module):
    """Neural network for fast energy prediction"""
    
    def __init__(self, input_dim: int = 6, hidden_dim: int = 256, n_layers: int = 4):
        super().__init__()
        
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        
        for _ in range(n_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
        
        layers.append(nn.Linear(hidden_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, step_params: torch.Tensor) -> torch.Tensor:
        """
        Predict energy from step parameters
        
        Args:
            step_params: (N, 6) tensor of step parameters
            
        Returns:
            Predicted energy
        """
        # Flatten for batch processing
        batch_size = step_params.shape[0]
        params_flat = step_params.view(batch_size, -1)
        
        # Predict energy
        energy = self.network(params_flat)
        
        return energy.squeeze()

class MLEnhancedMinimizer:
    """Machine learning enhanced energy minimizer"""
    
    def __init__(self, structure, device=None):
        self.structure = structure
        self.device = device or structure.device
        
        # Initialize neural network
        self.predictor = NeuralEnergyPredictor().to(self.device)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=1e-3)
        
        # Training data
        self.training_data = []
        
    def train_predictor(self, n_samples: int = 1000):
        """
        Train the neural energy predictor
        
        Args:
            n_samples: Number of training samples
        """
        print("Training neural energy predictor...")
        
        # Generate training data
        for _ in range(n_samples):
            # Random perturbation
            noise = torch.randn_like(self.structure.step_params) * 5.0
            perturbed_params = self.structure.step_params + noise
            
            # Compute true energy
            self.structure.step_params = perturbed_params
            self.structure.update_structure()
            true_energy = self.structure.compute_energy()
            
            self.training_data.append((perturbed_params.clone(), true_energy.item()))
        
        # Train network
        for epoch in range(100):
            total_loss = 0
            for params, true_energy in self.training_data:
                self.optimizer.zero_grad()
                
                predicted_energy = self.predictor(params.unsqueeze(0))
                loss = F.mse_loss(predicted_energy, 
                                 torch.tensor([true_energy], device=self.device))
                
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
            
            if epoch % 20 == 0:
                print(f"Epoch {epoch}: Loss = {total_loss/len(self.training_data):.6f}")
    
    def guided_minimize(self, n_iterations: int = 100):
        """
        Use ML predictions to guide minimization
        
        Args:
            n_iterations: Number of iterations
            
        Returns:
            Optimization results
        """
        energy_history = []
        
        for iteration in range(n_iterations):
            # Generate candidate moves
            n_candidates = 10
            candidates = []
            
            for _ in range(n_candidates):
                perturbation = torch.randn_like(self.structure.step_params) * 0.5
                candidate = self.structure.step_params + perturbation
                candidates.append(candidate)
            
            # Predict energies using neural network
            candidates_tensor = torch.stack(candidates)
            predicted_energies = self.predictor(candidates_tensor)
            
            # Select best candidate
            best_idx = torch.argmin(predicted_energies)
            self.structure.step_params = candidates[best_idx]
            
            # Compute true energy periodically
            if iteration % 10 == 0:
                self.structure.update_structure()
                true_energy = self.structure.compute_energy()
                energy_history.append(true_energy.item())
                print(f"Iteration {iteration}: Energy = {true_energy.item():.3f}")
        
        return {"energy_history": energy_history}
