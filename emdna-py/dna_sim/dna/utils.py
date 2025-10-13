import numpy as np
from bp_geometry import Triad
from constants import DEG_2_RAD, RAD_2_DEG

def euler_zyz(R_matrix: np.ndarray) -> np.ndarray:
    """Extract ZYZ Euler angles from rotation matrix"""
    if abs(R_matrix[2,2]) < 1:
        theta = np.arccos(R_matrix[2,2])
        phi = np.arctan2(R_matrix[1,2], R_matrix[0,2])
        psi = np.arctan2(R_matrix[2,1], -R_matrix[2,0])
    else:  # Gimbal lock
        theta = 0 if R_matrix[2,2] > 0 else np.pi
        phi = np.arctan2(R_matrix[1,0], R_matrix[0,0]) * (1 if R_matrix[2,2] > 0 else -1)
        psi = 0
    return np.array([phi, theta, psi])


def rotation_zyz(angles: np.ndarray) -> np.ndarray:
    """Create rotation matrix from ZYZ Euler angles"""
    phi, theta, psi = angles
    c1, s1 = np.cos(phi), np.sin(phi)
    c2, s2 = np.cos(theta), np.sin(theta)
    c3, s3 = np.cos(psi), np.sin(psi)
    
    return np.array([
        [c1*c2*c3 - s1*s3, -c1*c2*s3 - s1*c3, c1*s2],
        [s1*c2*c3 + c1*s3, -s1*c2*s3 + c1*c3, s1*s2],
        [-s2*c3, s2*s3, c2]
    ])


def params_to_matrix(params: np.ndarray) -> np.ndarray:
    """Convert step parameters [shift,slide,rise,tilt,roll,twist] to 4x4 matrix"""
    shift, slide, rise, tilt, roll, twist = params
    
    # Convert angles to radians
    tilt_r, roll_r, twist_r = tilt * DEG_2_RAD, roll * DEG_2_RAD, twist * DEG_2_RAD
    gamma = np.arctan2(tilt_r, roll_r)
    
    # Euler angles for rotation
    angles = np.array([
        twist_r/2 - gamma,
        np.hypot(tilt_r, roll_r),
        twist_r/2 + gamma
    ])
    
    # Mid-step frame for translation
    mid_angles = np.array([angles[0], angles[1]/2, (angles[2]-angles[0])/2])
    mid_rot = rotation_zyz(mid_angles)
    
    # Build 4x4 transformation
    T = np.eye(4)
    T[:3, :3] = rotation_zyz(angles)
    T[:3, 3] = mid_rot @ np.array([shift, slide, rise])
    
    return T


def triads_to_params(bp1: Triad, bp2: Triad) -> np.ndarray:
    """Extract step parameters from two base pair triads"""
    # Relative rotation
    R_rel = bp1.axes.T @ bp2.axes
    angles = euler_zyz(R_rel)
    
    # Rotation parameters
    gamma = (angles[2] - angles[0]) / 2
    tilt = angles[1] * np.sin(gamma) * RAD_2_DEG
    roll = angles[1] * np.cos(gamma) * RAD_2_DEG
    twist = (angles[0] + angles[2]) * RAD_2_DEG
    
    # Translation parameters (in mid-step frame)
    mid_angles = np.array([angles[0], angles[1]/2, gamma])
    mid_frame = Triad(bp1.mat @ np.vstack([np.hstack([rotation_zyz(mid_angles), [[0],[0],[0]]]), [0,0,0,1]]))
    translation = mid_frame.express_in(bp2.origin - bp1.origin)
    
    return np.array([translation[0], translation[1], translation[2], tilt, roll, twist])