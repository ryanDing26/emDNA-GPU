import numpy as np

class Triad:
    """Minimal coordinate frame (4x4 transformation matrix)"""
    
    def __init__(self, matrix: np.ndarray = None):
        self.mat = np.eye(4) if matrix is None else matrix.copy()
    
    @property
    def origin(self) -> np.ndarray:
        return self.mat[:3, 3]
    
    @property
    def axes(self) -> np.ndarray:
        return self.mat[:3, :3]
    
    def transform(self, T: np.ndarray) -> 'Triad':
        """Apply transformation and return new Triad"""
        return Triad(self.mat @ T)
    
    def express_in(self, vec: np.ndarray) -> np.ndarray:
        """Express vector in this frame"""
        return self.axes.T @ vec
    
    def express_out(self, vec: np.ndarray) -> np.ndarray:
        """Express vector from this frame to global"""
        return self.axes @ vec