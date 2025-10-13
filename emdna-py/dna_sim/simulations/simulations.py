from datetime import datetime
import numpy as np
from typing import Tuple, List
from scipy.spatial import KDTree
from sklearn.decomposition import PCA

# TODO remove this later; just to see where it is used.
def get_date() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# OptionsManager: just use argparse 

# Trigger: a literal counter; use itertools.count() or simple counter instead
# C++ Trigger → Simple counter
# from itertools import count
# counter = count()
# for _ in range(10):
#     if next(counter) >= 5:
#         print("Triggered!")

# SparseIndex.cpp/h (200+ lines) → NumPy masks or sets; will replace later
class SparseIndex:
    """Index container with flagging - or just use numpy masks"""
    def __init__(self, start: int, end: int):
        self.indices = np.arange(start, end)
        self.flags = np.zeros(len(self.indices), dtype=bool)
    
    def flag(self, positions):
        self.flags[positions] = True
    
    @property
    def clean(self):
        return self.indices[~self.flags]
    
    @property
    def flagged(self):
        return self.indices[self.flags]
# C++ SparseIndex → NumPy masks
# indices = np.arange(100)
# flags = np.random.random(100) > 0.5  # Random flagging
# clean = indices[~flags]
# flagged = indices[flags]

class PointCloud:
    """Point cloud operations - replaces 500+ lines with 30"""
    
    def __init__(self, points: np.ndarray):
        """points: (n, 3) array of 3D coordinates"""
        self.points = np.asarray(points)
        if self.points.ndim == 1:
            self.points = self.points.reshape(-1, 3)
        self.kdtree = KDTree(self.points)
    
    @property
    def center(self) -> np.ndarray:
        """Geometric center"""
        return self.points.mean(axis=0)
    
    def covariance_matrix(self) -> np.ndarray:
        """3x3 covariance matrix"""
        centered = self.points - self.center
        return np.cov(centered.T)
    
    def pca_frame(self) -> Tuple[np.ndarray, np.ndarray]:
        """PCA analysis - returns center and principal axes"""
        pca = PCA(n_components=3)
        pca.fit(self.points)
        return self.center, pca.components_
    
    def nearest_neighbors(self, point: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Find k nearest neighbors"""
        distances, indices = self.kdtree.query(point, k=k)
        return indices, distances
    
    def radius_search(self, point: np.ndarray, radius: float) -> List[int]:
        """Find all points within radius"""
        return self.kdtree.query_ball_point(point, radius)