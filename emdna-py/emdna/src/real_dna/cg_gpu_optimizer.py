import torch

class ConjugateGradientOptimizer:
    """Enhanced GPU-accelerated Conjugate Gradient optimizer"""
    
    def __init__(self, params, lr=0.001, max_line_search=20, restart_threshold=50):
        self.params = list(params)
        self.lr = lr
        self.max_line_search = max_line_search
        self.restart_threshold = restart_threshold
        self.prev_grad = None
        self.direction = None
        self.iteration = 0
        self.no_improvement_count = 0
        
    def zero_grad(self):
        """Reset (zero out) gradient for all parameters."""
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()
    
    def step(self, closure_with_grad, closure_no_grad, frozen_mask=None):
        """Perform one CG step with line search and automatic restarts.
        
        Parameters
        ----------
        closure_with_grad: callable
            Function that re-evaluates the model and returns the loss.
            Must compute gradients (`loss.backward()` internally).
        closure_no_grad: callable
            Function that re-evaluates the model loss without computing gradients.
            Used for line search evaluation under `torch.no_grad()`.
        frozen_mask: torch.BoolTensor, optional
            Boolean mask indicating which parameters are *frozen* (i.e., not updated).
            If provided, gradients at these positions will be set to zero.

        Returns
        -------
        loss : float
            Current loss value after this optimization step.
        """
        # Compute loss and gradient
        with torch.enable_grad():
            loss = closure_with_grad()
        
        for p in self.params:
            if p.grad is None:
                continue
                
            grad = p.grad.data.clone()
            
            # Apply frozen mask if provided
            if frozen_mask is not None:
                grad[frozen_mask] = 0
            
            # Check for restart conditions
            should_restart = (self.iteration == 0 or 
                            self.prev_grad is None or
                            self.iteration % self.restart_threshold == 0)
            
            if not should_restart and self.prev_grad is not None:
                # Check orthogonality for restart (Polak-Ribiere criterion)
                orthogonality = torch.abs(torch.dot(grad.flatten(), self.prev_grad.flatten()))
                grad_norm = torch.norm(grad.flatten())
                prev_norm = torch.norm(self.prev_grad.flatten())
                
                if orthogonality < 0.1 * grad_norm * prev_norm:
                    should_restart = True
            
            if should_restart:
                # Restart with steepest descent
                self.direction = -grad
                self.no_improvement_count = 0
            else:
                # Compute beta using Polak-Ribiere formula
                grad_diff = grad - self.prev_grad
                beta_pr = torch.dot(grad.flatten(), grad_diff.flatten()) / \
                         torch.dot(self.prev_grad.flatten(), self.prev_grad.flatten())
                
                # Use max(0, beta) to ensure descent direction
                beta = max(0, beta_pr.item())
                
                self.direction = -grad + beta * self.direction
            
            # Advanced line search
            alpha = self._advanced_line_search(p, closure_no_grad, grad)
            
            # Update parameters
            p.data.add_(self.direction, alpha=alpha)
            
            self.prev_grad = grad
            self.iteration += 1
        
        return loss
    
    def _line_search(self, param, closure_no_grad, grad):
        """Standard Armijo (backtracking) line search.

        This function adaptively reduces the step size (alpha)
        until the Armijo condition for sufficient decrease is satisfied.

        Parameters
        ----------
        param : torch.nn.Parameter
            The parameter tensor being updated.
        closure_no_grad : callable
            Function returning the current loss value without gradient computation.
        grad : torch.Tensor
            Current gradient of the loss with respect to the parameter.

        Returns
        -------
        alpha : float
            Chosen step size (may be reduced from initial learning rate).
        """
        alpha = self.lr
        c1 = 1e-4
        rho = 0.5
        
        # Compute initial loss and directional derivative
        with torch.no_grad():
            f0 = closure_no_grad().item()
            dg = torch.dot(grad.flatten(), self.direction.flatten()).item()
        
        # Backtracking line search
        for _ in range(self.max_line_search):
            param.data.add_(self.direction, alpha=alpha)
            
            with torch.no_grad():
                f_new = closure_no_grad().item()
            
            if f_new <= f0 + c1 * alpha * dg:
                param.data.add_(self.direction, alpha=-alpha)
                return alpha
            
            param.data.add_(self.direction, alpha=-alpha)
            alpha *= rho
        
        return self.lr * 0.001
    
    def _advanced_line_search(self, param, closure_no_grad, grad):
        """Advanced line search with bracketing and quadratic interpolation.

        This method seeks a step size (alpha) that approximately minimizes
        the loss along the current search direction using:
          1. Bracketing phase to bound the minimum.
          2. Quadratic interpolation between bounds.

        Parameters
        ----------
        param : torch.nn.Parameter
            Parameter being updated.
        closure_no_grad : callable
            Function that computes loss without gradient calculation.
        grad : torch.Tensor
            Current gradient tensor.

        Returns
        -------
        alpha : float
            Step size chosen via interpolation-based line search.
        """
        alpha = self.lr
        c1 = 1e-4
        
        # Compute initial values
        with torch.no_grad():
            f0 = closure_no_grad().item()
            dg0 = torch.dot(grad.flatten(), self.direction.flatten()).item()
        
        # If direction is not descent, restart
        if dg0 >= 0:
            self.direction = -grad
            dg0 = -torch.dot(grad.flatten(), grad.flatten()).item()
        
        # Bracketing phase
        alpha_low = 0.0
        alpha_high = 10.0 * self.lr
        
        for _ in range(self.max_line_search):
            param.data.add_(self.direction, alpha=alpha)
            
            with torch.no_grad():
                f_new = closure_no_grad().item()
            
            if f_new <= f0 + c1 * alpha * dg0:
                param.data.add_(self.direction, alpha=-alpha)
                return alpha
            
            param.data.add_(self.direction, alpha=-alpha)
            
            # Update bracket
            if f_new > f0 + c1 * alpha * dg0:
                alpha_high = alpha
            else:
                alpha_low = alpha
            
            # Quadratic interpolation
            alpha = alpha_low + 0.5 * (alpha_high - alpha_low)
        
        return self.lr * 0.001