#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze YOLO keypoint predictions against SPEED+ GT pose.

What this script does
---------------------
Given:
- SPEED+ validation.json containing GT pose (quaternion + translation) per image
- camera.json containing camera intrinsics (K)
- YOLO prediction .txt files containing: class bbox + 11 keypoints (x,y,v), x/y normalized in [0,1]

It computes:
- Per-image keypoint pixel errors and RMSE (only on predicted visible/occluded points, v>0)
- Per-keypoint error statistics (mean/median/p90)
- Outlier rates (e.g., max kp error > 50px, 100px)
- Coverage (how many predicted kp are used on average)

This isolates whether your pose errors come from keypoint localization failures.

Typical usage:
python analyze_yolo_kpts_vs_gt.py \
  --camera ../dataset/speedplusv2/camera.json \
  --gt_json ../dataset/speedplusv2/synthetic/validation.json \
  --pred_dir ../dataset/speedplus_yolo/predictions/val_nano \
  --img_ext .jpg
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
from scipy.spatial.transform import Rotation


# -----------------------------
# Tango 3D keypoints (meters)
# -----------------------------
TANGO_KEYPOINTS = np.array([
    [-0.370, -0.385, 0.3215],  # 0
    [-0.370,  0.385, 0.3215],  # 1
    [0.370,  0.385, 0.3215],  # 2
    [0.370, -0.385, 0.3215],  # 3
    [-0.370, -0.264, 0.0000],  # 4
    [-0.370,  0.304, 0.0000],  # 5
    [0.370,  0.304, 0.0000],  # 6
    [0.370, -0.264, 0.0000],  # 7
    [-0.5427, 0.4877, 0.2535],  # 8
    [0.5427, 0.4877, 0.2591],  # 9
    [0.3050, -0.5790, 0.2515],  # 10
], dtype=float)

N_KPTS = 11


# -----------------------------
# Basic stats utilities
# -----------------------------
def _finite(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def stats(arr: np.ndarray) -> Dict[str, float]:
    arr = _finite(arr)
    if arr.size == 0:
        return {"N": 0}
    return {
        "N": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
    }


def print_stats(name: str, arr: np.ndarray, unit: str = "") -> None:
    s = stats(arr)
    if s["N"] == 0:
        print(f"{name}: N=0")
        return
    u = f" {unit}" if unit else ""
    print(
        f"{name}: N={s['N']}  mean={s['mean']:.6g}{u}  median={s['median']:.6g}{u}  p90={s['p90']:.6g}{u}")


# -----------------------------
# Camera / projection
# -----------------------------
def load_camera(camera_path: Path) -> Tuple[np.ndarray, Optional[int], Optional[int]]:
    """
    Expects camera.json to include something like:
    { "cameraMatrix": [[fx,0,cx],[0,fy,cy],[0,0,1]], ... }
    Width/height may or may not be present; we try a few common keys.
    """
    cam = json.loads(camera_path.read_text())
    if "cameraMatrix" not in cam:
        raise ValueError(f"camera.json missing 'cameraMatrix': {camera_path}")
    K = np.array(cam["cameraMatrix"], dtype=float)

    W = None
    H = None
    for k in ["width", "W", "img_width", "image_width"]:
        if k in cam:
            W = int(cam[k])
            break
    for k in ["height", "H", "img_height", "image_height"]:
        if k in cam:
            H = int(cam[k])
            break

    return K, W, H


def normalize_quat_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float).reshape(4)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1, 0, 0, 0], dtype=float)
    return q / n


def quat_wxyz_to_R(q_wxyz: np.ndarray) -> np.ndarray:
    q = normalize_quat_wxyz(q_wxyz)
    # scipy wants [x,y,z,w]
    q_xyzw = np.array([q[1], q[2], q[3], q[0]], dtype=float)
    return Rotation.from_quat(q_xyzw).as_matrix()


def project_points(K: np.ndarray, R: np.ndarray, t: np.ndarray, P3d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    P3d: (N,3) in body frame
    R,t: body->camera
    Returns:
      uv: (N,2) pixel coords
      Z:  (N,) depth in camera frame
    """
    t = np.asarray(t, dtype=float).reshape(3)
    Pc = (P3d @ R.T) + t.reshape(1, 3)
    Z = Pc[:, 2].copy()

    eps = 1e-9
    Zs = np.where(np.abs(Z) < eps, eps, Z)

    x = Pc[:, 0] / Zs
    y = Pc[:, 1] / Zs

    uv_h = (K @ np.vstack([x, y, np.ones_like(x)])).T
    return uv_h[:, :2], Z


# -----------------------------
# Parsing validation.json (robust)
# -----------------------------
def infer_image_key(entry: Dict[str, Any]) -> Optional[str]:
    """
    Try to get the image filename from various possible keys.
    We return just the basename (e.g., 'img000014.jpg').
    """
    candidates = [
        "filename", "file_name", "image", "image_name", "img_name",
        "rgb", "name", "path", "img", "imagePath"
    ]
    for k in candidates:
        if k in entry and isinstance(entry[k], str) and entry[k].strip():
            return Path(entry[k]).name
    return None


def extract_pose(entry: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    SPEED+ style usually includes:
      q_vbs2tango (w,x,y,z)
      r_Vo2To_vbs_true (x,y,z)  # meters
    We support a few fallback key names.
    """
    q_keys = ["q_vbs2tango", "q_vbs2tango_true", "q", "quat", "quaternion"]
    t_keys = ["r_Vo2To_vbs_true", "t", "translation", "r"]

    q = None
    for k in q_keys:
        if k in entry:
            q = np.array(entry[k], dtype=float)
            break
    if q is None or q.size != 4:
        raise ValueError(
            f"Cannot find quaternion in entry keys={list(entry.keys())}")

    t = None
    for k in t_keys:
        if k in entry:
            t = np.array(entry[k], dtype=float)
            break
    if t is None or t.size != 3:
        raise ValueError(
            f"Cannot find translation in entry keys={list(entry.keys())}")

    return q.reshape(4), t.reshape(3)


def extract_wh(entry: Dict[str, Any], fallback_W: Optional[int], fallback_H: Optional[int], K: np.ndarray) -> Tuple[int, int]:
    """
    Determine image width/height.

    Priority:
    1) From GT entry if present
    2) From camera.json if present
    3) From camera intrinsics: W = 2*cx, H = 2*cy (SPEED+ default)
    """

    # 1) Try GT entry
    W = None
    H = None
    for k in ["width", "W", "img_width", "image_width"]:
        if k in entry:
            W = int(entry[k])
            break
    for k in ["height", "H", "img_height", "image_height"]:
        if k in entry:
            H = int(entry[k])
            break

    # 2) Fallback to camera.json
    if W is None:
        W = fallback_W
    if H is None:
        H = fallback_H

    # 3) Final fallback: infer from intrinsics (SPEED+)
    if W is None or H is None:
        cx = K[0, 2]
        cy = K[1, 2]
        W = int(round(2 * cx))
        H = int(round(2 * cy))

    return W, H
    """
    Get image width/height from entry if present, else from camera.json fallback.
    """
    W = None
    H = None
    for k in ["width", "W", "img_width", "image_width"]:
        if k in entry:
            W = int(entry[k])
            break
    for k in ["height", "H", "img_height", "image_height"]:
        if k in entry:
            H = int(entry[k])
            break

    if W is None:
        if fallback_W is None:
            raise ValueError(
                "Cannot determine image width (missing in GT and camera.json)")
        W = fallback_W
    if H is None:
        if fallback_H is None:
            raise ValueError(
                "Cannot determine image height (missing in GT and camera.json)")
        H = fallback_H

    return int(W), int(H)


def build_gt_index(gt_list: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Map basename -> entry for fast lookup.
    Only entries with a detectable image name are indexed.
    """
    idx: Dict[str, Dict[str, Any]] = {}
    for e in gt_list:
        name = infer_image_key(e)
        if name is not None:
            idx[name] = e
    return idx


# -----------------------------
# Parsing YOLO prediction txt
# -----------------------------
def parse_yolo_pose_line(line: str) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """
    YOLO pose label format (single object):
      class xc yc w h  x0 y0 v0 x1 y1 v1 ... x10 y10 v10

    x/y are normalized [0,1] relative to image size.

    Returns:
      cls: int
      bbox: (4,) normalized [xc,yc,w,h]
      kpts_xy: (11,2) normalized
      kpts_v: (11,) int visibility
    """
    toks = line.strip().split()
    if len(toks) < 1 + 4 + 3 * N_KPTS:
        raise ValueError(f"Line too short for YOLO pose (len={len(toks)})")

    cls = int(float(toks[0]))
    bbox = np.array([float(t) for t in toks[1:5]], dtype=float)

    k = toks[5:]
    k = np.array([float(t) for t in k], dtype=float).reshape(N_KPTS, 3)
    kpts_xy = k[:, :2].copy()
    kpts_v = k[:, 2].astype(int).copy()
    return cls, bbox, kpts_xy, kpts_v


def load_prediction_txt(txt_path: Path) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Returns:
      kpts_xy_norm: (11,2)
      kpts_v: (11,)
    If file empty or cannot parse, returns None.
    We take the first line only (assumes single object).
    """
    if not txt_path.exists():
        return None
    lines = [ln for ln in txt_path.read_text().splitlines() if ln.strip()]
    if len(lines) == 0:
        return None

    cls, bbox, kpts_xy, kpts_v = parse_yolo_pose_line(lines[0])
    # If you have multi-class, you can filter cls here, but for Tango it's usually 0.
    return kpts_xy, kpts_v


# -----------------------------
# Main analysis
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True, help="Path to camera.json")
    ap.add_argument("--gt_json", required=True,
                    help="Path to validation.json (SPEED+ GT)")
    ap.add_argument("--pred_dir", required=True,
                    help="Directory with YOLO prediction .txt files")
    ap.add_argument("--img_ext", default=".jpg",
                    help="Image extension used in GT filenames, e.g. .jpg")
    ap.add_argument("--max_files", type=int, default=0,
                    help="Limit number of prediction files (0 = all)")
    ap.add_argument("--outlier50", type=float, default=50.0,
                    help="Outlier threshold in px")
    ap.add_argument("--outlier100", type=float, default=100.0,
                    help="Outlier threshold in px")
    args = ap.parse_args()

    camera_path = Path(args.camera)
    gt_path = Path(args.gt_json)
    pred_dir = Path(args.pred_dir)

    if not pred_dir.exists():
        raise FileNotFoundError(f"pred_dir not found: {pred_dir}")

    K, camW, camH = load_camera(camera_path)

    gt_list = json.loads(gt_path.read_text())
    if not isinstance(gt_list, list):
        raise ValueError("validation.json should be a list of entries")

    gt_index = build_gt_index(gt_list)

    # Collect prediction txt files
    txt_files = sorted(pred_dir.glob("*.txt"))
    if args.max_files and args.max_files > 0:
        txt_files = txt_files[: args.max_files]

    if len(txt_files) == 0:
        raise RuntimeError(f"No .txt files found in {pred_dir}")

    # Global accumulators
    img_rmse = []
    img_maxerr = []
    img_used_kpts = []

    # Per-keypoint accumulators
    kp_errors: List[List[float]] = [[] for _ in range(N_KPTS)]
    kp_counts = np.zeros(N_KPTS, dtype=int)

    missing_gt = 0
    parsed = 0

    for txt in txt_files:
        stem = txt.stem  # e.g. img000014
        # We try to match GT entry by filename
        possible_names = [
            f"{stem}{args.img_ext}",
            f"{stem}.png",
            f"{stem}.jpg",
            f"{stem}.jpeg",
        ]

        gt_entry = None
        for nm in possible_names:
            if nm in gt_index:
                gt_entry = gt_index[nm]
                break

        # Fallback: if GT doesn't store names in a recognizable way
        if gt_entry is None:
            missing_gt += 1
            continue

        # Load prediction
        pred = load_prediction_txt(txt)
        if pred is None:
            continue
        kpts_xy_norm, kpts_v = pred

        # Read GT pose and dimensions
        q_true, t_true = extract_pose(gt_entry)
        W, H = extract_wh(gt_entry, camW, camH, K)

        # Convert YOLO normalized -> pixel
        pred_uv = kpts_xy_norm.copy()
        pred_uv[:, 0] *= W
        pred_uv[:, 1] *= H

        # Project GT keypoints -> pixel
        R_true = quat_wxyz_to_R(q_true)
        gt_uv, gt_Z = project_points(K, R_true, t_true, TANGO_KEYPOINTS)

        # Define which keypoints we evaluate:
        # - We only evaluate points with predicted v>0 (occluded or visible)
        # - Additionally, we ignore GT points behind camera (Z<=0), because they are not physically projectable
        use = (kpts_v > 0) & (gt_Z > 0)

        n_use = int(np.sum(use))
        if n_use < 1:
            # No usable points in this prediction
            continue

        # Compute per-keypoint pixel error
        dif = pred_uv[use] - gt_uv[use]
        err = np.linalg.norm(dif, axis=1)  # (n_use,)

        # Per-image RMSE and max error
        rmse = float(np.sqrt(np.mean(err**2)))
        mx = float(np.max(err))

        img_rmse.append(rmse)
        img_maxerr.append(mx)
        img_used_kpts.append(n_use)

        # Accumulate per-keypoint stats
        use_idx = np.where(use)[0]
        for idx, e in zip(use_idx.tolist(), err.tolist()):
            kp_errors[idx].append(e)
            kp_counts[idx] += 1

        parsed += 1

    img_rmse = np.array(img_rmse, dtype=float)
    img_maxerr = np.array(img_maxerr, dtype=float)
    img_used_kpts = np.array(img_used_kpts, dtype=float)

    print("\n" + "=" * 90)
    print("YOLO KEYPOINT ERROR ANALYSIS (Predictions vs GT projection)")
    print(f"GT json      : {gt_path}")
    print(f"Pred dir     : {pred_dir}")
    print(f"Camera       : {camera_path}")
    print(f"Prediction files found : {len(txt_files)}")
    print(f"Predictions matched+parsed: {parsed}")
    print(f"Missing GT matches       : {missing_gt}")
    print("=" * 90 + "\n")

    # Global image-level stats
    print("IMAGE-LEVEL STATS (computed on predicted points with v>0 and GT Z>0)")
    print_stats("RMSE per image", img_rmse, "px")
    print_stats("Max kp error/image", img_maxerr, "px")
    print_stats("Used keypoints/image", img_used_kpts, "kpts")

    if img_maxerr.size > 0:
        out50 = float(np.mean(img_maxerr > args.outlier50) * 100.0)
        out100 = float(np.mean(img_maxerr > args.outlier100) * 100.0)
        print(f"\nOUTLIER RATES (based on max kp error in each image)")
        print(
            f"% images with max_kp_error > {args.outlier50:.1f}px : {out50:.2f}%")
        print(
            f"% images with max_kp_error > {args.outlier100:.1f}px: {out100:.2f}%")

    # Per-keypoint stats
    print("\nPER-KEYPOINT ERROR STATS (px)")
    for i in range(N_KPTS):
        arr = np.array(kp_errors[i], dtype=float)
        if arr.size == 0:
            print(f"KP{i:02d}: N=0")
        else:
            s = stats(arr)
            print(
                f"KP{i:02d}: N={s['N']}  mean={s['mean']:.4g}px  median={s['median']:.4g}px  p90={s['p90']:.4g}px")

    # Quick interpretation helpers
    print("\nINTERPRETATION HINTS")
    print("- If RMSE per image is >> 10 px or max errors often exceed 50-100 px, then keypoints are not just noisy:")
    print("  they are frequently structurally wrong (swap/outlier/domain gap).")
    print("- If some KP have much higher error than others, those points are likely ambiguous and dominate pose error.")
    print("- If 'Used keypoints/image' is high but errors are high, visibility flag v is NOT a reliability/confidence measure.")
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()
