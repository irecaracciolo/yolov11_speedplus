# geometry_visibility.py
# -*- coding: utf-8 -*-

"""
Geometry & visibility utilities for SPEED+ Tango spacecraft.

This module is extracted and refactored from the user's dataset-export script
(used to generate YOLO pose labels). It provides:

- Tango keypoints (3D model, body frame) [m]
- Triangulated main-body faces for occlusion tests
- Optional line segments for appendages (panels/antenna), for debug/plots
- Quaternion [w,x,y,z] -> rotation matrix
- 3D -> 2D projection (camera intrinsics K, pose R,t)
- Visibility flags computed with raycasting (Möller–Trumbore):
    0 = not visible (behind camera OR outside image bounds)
    1 = occluded (in front + in image, but ray hits body before the keypoint)
    2 = visible (in front + in image, and not occluded)

Conventions:
- Camera frame: camera at origin, looking along +Z.
- Pose: body->camera rotation R, translation t, so that:
      P_cam = R * P_body + t
  In code we use the equivalent vectorized form:
      P_cam = (P_body @ R.T) + t
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


# =============================================================================
# Tango 3D keypoints in body frame [m]
# =============================================================================
TANGO_KEYPOINTS = np.array([
    [-0.370, -0.385, 0.3215],  # 0: top-left-back
    [-0.370,  0.385, 0.3215],  # 1: top-left-front
    [0.370,  0.385, 0.3215],  # 2: top-right-front
    [0.370, -0.385, 0.3215],  # 3: top-right-back
    [-0.370, -0.264, 0.0000],  # 4: bottom-left-back
    [-0.370,  0.304, 0.0000],  # 5: bottom-left-front
    [0.370,  0.304, 0.0000],  # 6: bottom-right-front
    [0.370, -0.264, 0.0000],  # 7: bottom-right-back
    [-0.5427, 0.4877, 0.2535],  # 8: left solar panel tip
    [0.5427, 0.4877, 0.2591],  # 9: right solar panel tip
    [0.3050, -0.5790, 0.2515],  # 10: antenna tip
], dtype=float)


def get_tango_faces() -> list[list[int]]:
    """
    Triangulated faces of the main body only (keypoints 0-7).

    Note: appendages are NOT modeled as surfaces here.
    For occlusion, this is usually sufficient for Tango in SPEED+.
    """
    return [
        # Top face (z=0.3215) -> 2 triangles
        [0, 1, 2],
        [0, 2, 3],

        # Bottom face (z=0.0) -> 2 triangles
        [4, 6, 5],
        [4, 7, 6],

        # Front face (+y) -> 2 triangles
        [1, 2, 6],
        [1, 6, 5],

        # Back face (-y) -> 2 triangles
        [0, 7, 4],
        [0, 3, 7],

        # Left face (-x) -> 2 triangles
        [0, 1, 5],
        [0, 5, 4],

        # Right face (+x) -> 2 triangles
        [2, 3, 7],
        [2, 7, 6],
    ]


def get_tango_lines() -> list[list[int]]:
    """
    Simple line segments for appendages (useful only for visualization).
    """
    return [
        [1, 8],   # left solar panel
        [2, 9],   # right solar panel
        [3, 10],  # antenna
    ]


# =============================================================================
# Pose & projection
# =============================================================================
def quaternion_to_rotation_matrix(q_wxyz: np.ndarray) -> np.ndarray:
    """
    Convert quaternion [w, x, y, z] to rotation matrix (3x3).

    Args:
        q_wxyz: array-like (4,)

    Returns:
        R: (3,3) rotation matrix (body->camera)
    """
    q = np.asarray(q_wxyz, dtype=float).reshape(4)
    n = np.linalg.norm(q)
    if n > 1e-12:
        q = q / n
    w, x, y, z = q

    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ], dtype=float)


def transform_points_body_to_camera(P_body: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Transform 3D points from body frame to camera frame using:
        P_cam = R * P_body + t

    Vectorized as:
        P_cam = (P_body @ R.T) + t

    Args:
        P_body: (N,3)
        R: (3,3)
        t: (3,)

    Returns:
        P_cam: (N,3)
    """
    P_body = np.asarray(P_body, dtype=float)
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float).reshape(3)
    return (P_body @ R.T) + t.reshape(1, 3)


def project_points(K: np.ndarray, R: np.ndarray, t: np.ndarray, P_body: np.ndarray):
    """
    Project 3D points into the image plane.

    Args:
        K: (3,3) camera intrinsic matrix
        R: (3,3) body->camera rotation
        t: (3,) translation in camera frame
        P_body: (N,3) points in body frame

    Returns:
        uv: (N,2) pixel coordinates
        Z:  (N,) depths in camera frame
        P_cam: (N,3) points in camera frame
    """
    K = np.asarray(K, dtype=float)
    P_cam = transform_points_body_to_camera(P_body, R, t)
    Z = P_cam[:, 2].copy()

    eps = 1e-9
    Zs = np.where(np.abs(Z) < eps, eps, Z)

    x = P_cam[:, 0] / Zs
    y = P_cam[:, 1] / Zs

    uv_h = (K @ np.vstack([x, y, np.ones_like(x)])).T  # (N,3)
    uv = uv_h[:, :2]
    return uv, Z, P_cam


# =============================================================================
# Raycasting visibility (Möller–Trumbore)
# =============================================================================
@dataclass(frozen=True)
class RaycastParams:
    """
    Parameters controlling numerical stability in raycasting.
    """
    eps_parallel: float = 1e-6   # threshold for ray parallelism
    eps_behind: float = 1e-6     # intersection behind origin
    eps_hit: float = 1e-4        # margin vs keypoint distance


def ray_triangle_intersection(ray_origin, ray_dir, v0, v1, v2, eps_parallel=1e-6, eps_behind=1e-6):
    """
    Möller–Trumbore ray-triangle intersection.

    Args:
        ray_origin: (3,)
        ray_dir: (3,) normalized
        v0,v1,v2: (3,) triangle vertices
        eps_parallel: parallel threshold
        eps_behind: threshold for intersections behind origin

    Returns:
        hit (bool), t (float)
    """
    edge1 = v1 - v0
    edge2 = v2 - v0

    h = np.cross(ray_dir, edge2)
    a = float(np.dot(edge1, h))

    if abs(a) < eps_parallel:
        return False, float("inf")

    f = 1.0 / a
    s = ray_origin - v0
    u = f * float(np.dot(s, h))
    if u < 0.0 or u > 1.0:
        return False, float("inf")

    q = np.cross(s, edge1)
    v = f * float(np.dot(ray_dir, q))
    if v < 0.0 or (u + v) > 1.0:
        return False, float("inf")

    t = f * float(np.dot(edge2, q))
    if t < eps_behind:
        return False, float("inf")

    return True, t


def is_keypoint_visible_raycasting(
    keypoint_idx: int,
    keypoints_cam: np.ndarray,
    faces: list[list[int]] | None = None,
    params: RaycastParams = RaycastParams(),
) -> bool:
    """
    Visibility of one keypoint using raycasting.

    A keypoint is visible if the ray from camera origin to the keypoint
    does NOT intersect any main-body triangle at a distance < dist(keypoint).

    Args:
        keypoint_idx: keypoint index
        keypoints_cam: (N,3) keypoints in camera frame
        faces: optional list of triangles; if None uses get_tango_faces()
        params: numerical stability parameters

    Returns:
        True if visible, False if occluded
    """
    if faces is None:
        faces = get_tango_faces()

    cam_o = np.array([0.0, 0.0, 0.0], dtype=float)
    p = np.asarray(keypoints_cam, dtype=float)[keypoint_idx]

    ray = p - cam_o
    dist = float(np.linalg.norm(ray))
    if dist < 1e-9:
        return True

    ray_dir = ray / dist

    for tri in faces:
        if keypoint_idx in tri:
            # Avoid self-intersection on triangles containing the point
            continue

        i0, i1, i2 = tri
        v0 = keypoints_cam[i0]
        v1 = keypoints_cam[i1]
        v2 = keypoints_cam[i2]

        hit, t = ray_triangle_intersection(
            cam_o, ray_dir, v0, v1, v2,
            eps_parallel=params.eps_parallel,
            eps_behind=params.eps_behind
        )

        # If hit occurs before reaching the keypoint -> occluded
        if hit and (t < dist - params.eps_hit):
            return False

    return True


def visibility_flags_raycasting(
    uv: np.ndarray,
    Z: np.ndarray,
    W: int,
    H: int,
    keypoints_cam: np.ndarray,
    faces: list[list[int]] | None = None,
    params: RaycastParams = RaycastParams(),
) -> np.ndarray:
    """
    Compute visibility flags (0/1/2) for all keypoints.

    Args:
        uv: (N,2) projected pixels
        Z: (N,) depth in camera frame
        W,H: image size
        keypoints_cam: (N,3) camera-frame points (for raycasting)
        faces: optional triangle list
        params: raycasting parameters

    Returns:
        flags: (N,) int array with values in {0,1,2}
    """
    if faces is None:
        faces = get_tango_faces()

    uv = np.asarray(uv, dtype=float)
    Z = np.asarray(Z, dtype=float)
    keypoints_cam = np.asarray(keypoints_cam, dtype=float)

    flags = np.zeros((uv.shape[0],), dtype=int)

    for i, ((u, v), z) in enumerate(zip(uv, Z)):
        in_front = (z > 0.0)
        in_img = (0.0 <= u < float(W)) and (0.0 <= v < float(H))

        if not (in_front and in_img):
            flags[i] = 0
            continue

        vis = is_keypoint_visible_raycasting(
            i, keypoints_cam, faces=faces, params=params)
        flags[i] = 2 if vis else 1

    return flags


# =============================================================================
# Convenience wrapper: compute model visibility directly from pose
# =============================================================================
def model_visibility_from_pose(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    W: int,
    H: int,
    keypoints_body: np.ndarray = TANGO_KEYPOINTS,
    params: RaycastParams = RaycastParams(),
):
    """
    Convenience function used in evaluation/refinement:
    - projects keypoints
    - computes raycasting visibility

    Returns:
        uv, Z, keypoints_cam, flags
    """
    uv, Z, keypoints_cam = project_points(K, R, t, keypoints_body)
    flags = visibility_flags_raycasting(
        uv, Z, W, H, keypoints_cam, params=params)
    return uv, Z, keypoints_cam, flags
