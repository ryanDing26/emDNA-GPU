import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


# ============================================================================
# SEGMENT OPERATIONS (replaces 100+ line Segment class)
# ============================================================================

def segment_tangent(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Unit tangent vector from p1 to p2"""
    t = p2 - p1
    return t / np.linalg.norm(t)


def turning_angle(t1: np.ndarray, t2: np.ndarray) -> float:
    """Angle between two tangent vectors [0, π]"""
    return np.arccos(np.clip(np.dot(t1, t2), -1, 1))


def binormal(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Normalized binormal vector"""
    b = np.cross(t1, t2)
    norm = np.linalg.norm(b)
    return b / norm if norm > 1e-10 else np.array([0, 0, 1])


# ============================================================================
# CURVE TOPOLOGY (replaces 200+ line CurveTopology class)
# ============================================================================

def writhe(points: np.ndarray) -> float:
    """Calculate writhing number of a closed curve
    
    Args:
        points: (n, 3) array of curve vertices
    Returns:
        Writhing number
    """
    n = len(points)
    if n < 4:
        return 0.0
    
    # Close the curve
    pts = np.vstack([points, points[0]])
    wr = 0.0
    
    # Double sum over segment pairs
    for i in range(n):
        r1, r2 = pts[i], pts[i+1]
        t1 = segment_tangent(r1, r2)
        
        for j in range(i+2, n):
            if j == n-1 and i == 0:  # Skip adjacent segments
                continue
                
            r3, r4 = pts[j], pts[j+1]
            t2 = segment_tangent(r3, r4)
            
            # Gauss integral for segment pair
            for s1, s2 in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                p1 = r1 + s1 * (r2 - r1)
                p2 = r3 + s2 * (r4 - r3)
                r12 = p2 - p1
                r12_norm = np.linalg.norm(r12)
                
                if r12_norm > 1e-10:
                    sign = 1 if (s1 + s2) % 2 == 0 else -1
                    wr += sign * np.dot(np.cross(t1, t2), r12) / r12_norm**3
    
    return wr / (4 * np.pi)


def linking_number(curve1: np.ndarray, curve2: np.ndarray) -> float:
    """Calculate linking number between two closed curves
    
    Args:
        curve1, curve2: (n, 3) arrays of curve vertices
    Returns:
        Linking number
    """
    n1, n2 = len(curve1), len(curve2)
    c1 = np.vstack([curve1, curve1[0]])
    c2 = np.vstack([curve2, curve2[0]])
    lk = 0.0
    
    for i in range(n1):
        r1, r2 = c1[i], c1[i+1]
        t1 = segment_tangent(r1, r2)
        
        for j in range(n2):
            r3, r4 = c2[j], c2[j+1]
            t2 = segment_tangent(r3, r4)
            
            # Gauss integral
            for s1, s2 in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                p1 = r1 + s1 * (r2 - r1)
                p2 = r3 + s2 * (r4 - r3)
                r12 = p2 - p1
                r12_norm = np.linalg.norm(r12)
                
                if r12_norm > 1e-10:
                    sign = 1 if (s1 + s2) % 2 == 0 else -1
                    lk += sign * np.dot(np.cross(t1, t2), r12) / r12_norm**3
    
    return lk / (4 * np.pi)


def writhe_gradient(points: np.ndarray) -> np.ndarray:
    """Calculate gradient of writhing number
    
    Args:
        points: (n, 3) array of curve vertices
    Returns:
        (n, 3) gradient array
    """
    n = len(points)
    grad = np.zeros_like(points)
    pts = np.vstack([points, points[0]])
    
    for i in range(n):
        # Get the 4 segments affecting vertex i
        s_imm = segment_tangent(pts[i-2], pts[i-1]) if i >= 2 else segment_tangent(pts[n-2], pts[n-1])
        s_im = segment_tangent(pts[i-1], pts[i]) if i >= 1 else segment_tangent(pts[n-1], pts[0])
        s_i = segment_tangent(pts[i], pts[i+1])
        s_ip = segment_tangent(pts[i+1], pts[i+2] if i < n-1 else pts[1])
        
        # Compute gradient contribution
        b1 = binormal(s_imm, s_im)
        b2 = binormal(s_im, s_i)
        b3 = binormal(s_i, s_ip)
        
        a1 = turning_angle(s_imm, s_im)
        a2 = turning_angle(s_im, s_i)
        a3 = turning_angle(s_i, s_ip)
        
        l_im = np.linalg.norm(pts[i] - pts[i-1] if i > 0 else pts[0] - pts[n-1])
        l_i = np.linalg.norm(pts[i+1] - pts[i])
        
        grad[i] = -(1/(2*np.pi)) * (
            (1/l_im) * b1 * np.tan(a1/2) +
            (1/l_im - 1/l_i) * b2 * np.tan(a2/2) -
            (1/l_i) * b3 * np.tan(a3/2)
        )
    
    return grad


# ============================================================================
# TWIST DENSITY (replaces 150+ line BpStepTwistDensity class)
# ============================================================================

def compute_twist_density(base_pairs: List[np.ndarray]) -> np.ndarray:
    """Calculate twist density for DNA base pairs
    
    Args:
        base_pairs: List of Triad objects or 4x4 matrices
    Returns:
        (n, 3) array with [short_axis_twist, long_axis_twist, avg_twist]
    """
    n = len(base_pairs)
    if n < 2:
        return np.zeros((n, 3))
    
    # Extract origins to form centerline
    origins = np.array([bp[:3, 3] if len(bp.shape) == 2 else bp for bp in base_pairs])
    
    # Compute tangents at each vertex
    tangents = np.zeros((n, 3))
    for i in range(n):
        prev_idx = (i - 1) % n
        next_idx = (i + 1) % n
        tangents[i] = segment_tangent(origins[prev_idx], origins[next_idx])
    
    # Compute twist densities
    twist_densities = np.zeros((n, 3))
    for i in range(n):
        next_idx = (i + 1) % n
        
        # Get base pair axes (assuming 4x4 transformation matrices)
        if len(base_pairs[i].shape) == 2:  # Matrix form
            bp1_axes = base_pairs[i][:3, :3]
            bp2_axes = base_pairs[next_idx][:3, :3]
        else:  # Just positions
            # Create dummy frames
            bp1_axes = np.eye(3)
            bp2_axes = np.eye(3)
        
        # Project onto tangent plane and compute twist
        t = tangents[i]
        
        # Project axes onto plane perpendicular to tangent
        proj1_x = bp1_axes[:, 0] - np.dot(bp1_axes[:, 0], t) * t
        proj2_x = bp2_axes[:, 0] - np.dot(bp2_axes[:, 0], t) * t
        proj1_y = bp1_axes[:, 1] - np.dot(bp1_axes[:, 1], t) * t
        proj2_y = bp2_axes[:, 1] - np.dot(bp2_axes[:, 1], t) * t
        
        # Normalize
        proj1_x /= np.linalg.norm(proj1_x) + 1e-10
        proj2_x /= np.linalg.norm(proj2_x) + 1e-10
        proj1_y /= np.linalg.norm(proj1_y) + 1e-10
        proj2_y /= np.linalg.norm(proj2_y) + 1e-10
        
        # Calculate twist angles
        short_twist = np.arctan2(np.dot(np.cross(proj1_x, proj2_x), t), 
                                 np.dot(proj1_x, proj2_x))
        long_twist = np.arctan2(np.dot(np.cross(proj1_y, proj2_y), t),
                               np.dot(proj1_y, proj2_y))
        
        # Average axis
        avg1 = (proj1_x + proj1_y) / 2
        avg2 = (proj2_x + proj2_y) / 2
        avg1 /= np.linalg.norm(avg1) + 1e-10
        avg2 /= np.linalg.norm(avg2) + 1e-10
        avg_twist = np.arctan2(np.dot(np.cross(avg1, avg2), t),
                              np.dot(avg1, avg2))
        
        # Wrap angles to [-π, π]
        for twist in [short_twist, long_twist, avg_twist]:
            if twist > np.pi:
                twist -= 2 * np.pi
            elif twist < -np.pi:
                twist += 2 * np.pi
        
        twist_densities[i] = [short_twist, long_twist, avg_twist]
    
    return twist_densities


# ============================================================================
# DISCRETE RIBBON (replaces 150+ line DiscreteRibbon class)
# ============================================================================

def ribbon_twist(base_curve: np.ndarray, edge_curve: np.ndarray) -> float:
    """Calculate total twist of a discrete ribbon
    
    Args:
        base_curve: (n, 3) centerline points
        edge_curve: (n, 3) edge reference points
    Returns:
        Total twist in turns
    """
    n = len(base_curve)
    total_twist = 0.0
    
    for i in range(n):
        # Get tangent
        next_idx = (i + 1) % n
        t = segment_tangent(base_curve[i], base_curve[next_idx])
        
        # Material vectors
        v1 = edge_curve[i] - base_curve[i]
        v2 = edge_curve[next_idx] - base_curve[next_idx]
        
        # Project onto perpendicular plane
        v1 = v1 - np.dot(v1, t) * t
        v2 = v2 - np.dot(v2, t) * t
        v1 /= np.linalg.norm(v1) + 1e-10
        v2 /= np.linalg.norm(v2) + 1e-10
        
        # Twist angle
        twist = np.arctan2(np.dot(np.cross(v1, v2), t), np.dot(v1, v2))
        total_twist += twist
    
    return total_twist / (2 * np.pi)


def ribbon_properties(base_curve: np.ndarray, edge_curve: np.ndarray) -> dict:
    """Calculate all ribbon topological properties
    
    Returns dict with 'writhe', 'linking', 'twist' values
    """
    return {
        'writhe': writhe(base_curve),
        'linking': linking_number(base_curve, edge_curve),
        'twist': ribbon_twist(base_curve, edge_curve)
    }


# ============================================================================
# SHAPES (replaces 300+ lines of Shape classes)
# ============================================================================

@dataclass
class Shape:
    """Base shape - just store position and orientation"""
    position: np.ndarray = None
    orientation: np.ndarray = None  # 3x3 rotation matrix
    
    def __post_init__(self):
        if self.position is None:
            self.position = np.zeros(3)
        if self.orientation is None:
            self.orientation = np.eye(3)
    
    def transform_point(self, p: np.ndarray) -> np.ndarray:
        """Transform point to shape's local coordinates"""
        return self.orientation.T @ (p - self.position)


def point_in_sphere(point: np.ndarray, center: np.ndarray, radius: float) -> bool:
    """Check if point is inside sphere with given center and radius.
    
    Parameters
    ----------
    point: np.ndarray
        Point being inspected
    center: np.ndarray
        Specified center of sphere
    radius: float
        Specified radius of array

    Returns
    -------
    bool
        True if point is within sphere, False otherwise
    """
    return np.linalg.norm(point - center) < radius


def point_in_cylinder(point: np.ndarray, base: np.ndarray, 
                      axis: np.ndarray, radius: float, height: float) -> bool:
    """Check if point is inside cylinder
    
    Args:
        point: Test point
        base: Cylinder base center
        axis: Unit axis vector
        radius: Cylinder radius
        height: Cylinder height
    """
    # Vector from base to point
    d = point - base
    
    # Projection along axis
    h = np.dot(d, axis)
    if h < 0 or h > height:
        return False
    
    # Distance from axis
    perp = d - h * axis
    return np.linalg.norm(perp) < radius