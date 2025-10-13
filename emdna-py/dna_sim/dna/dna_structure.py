import numpy as np
import pandas as pd
from bp_geometry import Triad
from typing import List, Tuple
from utils import params_to_matrix, triads_to_params

class DNAStructure:
    """Simplified DNA structure container"""
    
    def __init__(self, sequence: str = None, params: np.ndarray = None):
        """
        Initialize with sequence and/or parameters
        params: (n_steps, 6) array of [shift,slide,rise,tilt,roll,twist]
        """
        self.sequence = sequence or ""
        
        if params is not None:
            self.params = np.atleast_2d(params)
        elif sequence:
            # Default B-DNA parameters
            n_steps = len(sequence) - 1
            self.params = np.tile([0, 0, 3.4, 0, 0, 36], (n_steps, 1))
        else:
            self.params = np.empty((0, 6))
    
    @property
    def n_bp(self) -> int:
        return len(self.params) + 1
    
    def get_triads(self, origin: np.ndarray = None) -> List[Triad]:
        """Reconstruct all base pair triads"""
        if origin is None:
            origin = np.zeros(3)
        
        triads = [Triad()]  # First bp at origin
        
        # Build cumulative transformations
        T_cumul = np.eye(4)
        for params in self.params:
            T_cumul = T_cumul @ params_to_matrix(params)
            triads.append(Triad(T_cumul))
        
        return triads
    
    def get_backbone_coords(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get simplified backbone coordinates (two strands)"""
        triads = self.get_triads()
        
        # Simple model: backbone points offset from bp origin
        strand1 = np.array([t.origin + t.axes @ [0, -5, 0] for t in triads])
        strand2 = np.array([t.origin + t.axes @ [0, 5, 0] for t in triads])
        
        return strand1, strand2
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert parameters to DataFrame"""
        if len(self.params) == 0:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.params, 
                         columns=['shift', 'slide', 'rise', 'tilt', 'roll', 'twist'])
        if self.sequence:
            df['step'] = [self.sequence[i:i+2] for i in range(len(self.sequence)-1)]
        return df
    
    @classmethod
    def from_triads(cls, triads: List[Triad], sequence: str = None) -> 'DNAStructure':
        """Create from list of base pair triads"""
        if len(triads) < 2:
            return cls(sequence=sequence)
        
        params = np.array([triads_to_params(triads[i], triads[i+1]) 
                          for i in range(len(triads)-1)])
        return cls(sequence=sequence, params=params)