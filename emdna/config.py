import torch
# Configure device and precision
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dtype = torch.float64  # Double precision for better convergence