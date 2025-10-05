import torch
import cupy as cp
import numpy as np
from enum import Enum
from typing import Optional, Union

# GPU device management
class DeviceType(Enum):
    """Device types for computation"""
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"  # Apple Silicon

class GPUManager:
    """Manages GPU device selection and memory"""
    
    @staticmethod
    def get_device() -> torch.device:
        """Auto-detect and return best available device"""
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    
    @staticmethod
    def to_gpu(array: np.ndarray, device: Optional[torch.device] = None) -> Union[cp.ndarray, torch.Tensor]:
        """Convert numpy array to GPU array"""
        if device is None:
            device = GPUManager.get_device()
        
        if device.type == "cuda" and cp.cuda.is_available():
            return cp.asarray(array)
        else:
            return torch.from_numpy(array).to(device)
    
    @staticmethod
    def to_cpu(array: Union[cp.ndarray, torch.Tensor]) -> np.ndarray:
        """Convert GPU array back to CPU numpy array"""
        if isinstance(array, cp.ndarray):
            return cp.asnumpy(array)
        elif isinstance(array, torch.Tensor):
            return array.cpu().numpy()
        else:
            return array