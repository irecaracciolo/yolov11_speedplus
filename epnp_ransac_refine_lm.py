#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SPEED+ evaluation:
YOLO keypoints (x y vis only) -> EPnP + RANSAC -> (optional) TopK spread-aware -> LM refine (OpenCV ITERATIVE) -> metrics.

Key fixes vs the earlier version:
- Cheirality gating (reject / fallback if t_z <= 0 or too many points behind camera)
- TopK selection is NOT just smallest reprojection error: it enforces 3D spread among the best candidates
- Logs and reports RMSE on:
    * TopK set (used for refine)
    * RANSAC inliers set
    * All valid keypoints (vis>0 or vis==2)
  so you can see if RMSE=4 px was "too optimistic"
- Robust GT quaternion convention auto-detect (order + direction). Rotation error computed from matrices.

Expected YOLO txt format:
  A) cls x y w h (x y v)*11
  B) cls x y w h conf (x y v)*11
If multiple lines: chooses the one with highest bbox conf (if present), else first.

Usage:
python epnp_ransac_refine_lm_full.py \
  --camera /path/to/camera.json \
  --ground_truth /path/to/annotations.json \
  --predictions /path/to/preds_txt \
  --output results_epnp_ransac_lm_full.json \
  --ransac_px 8 --topk 8 --min_k 6

Tips:
- If failure rate is high, try --ransac_px 10 or 12
- If translation worsens, try --no_topk (use all inliers for refine) OR reduce topk to 6 and enable spread-aware (default)
- If you want only vis==2: add --only_visible
"""

from __future__ import annotations
import matplotlib.pyplot as plt

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import cv2
from scipy.spatial.transform import Rotation

import matplotlib
matplotlib.use("Agg")


# =============================================================================
# Tango keypoints (object frame, meters)
# =============================================================================

TANGO_KEYPOINTS = np.array([
    [-0.370, -0.385, 0.3215],  # 0
    [-0.370,  0.385, 0.3215],  # 1
    [0.370,  0.385, 0.3215],   # 2
    [0.370, -0.385, 0.3215],   # 3
    [-0.370, -0.264, 0.0000],  # 4
    [-0.370,  0.304, 0.0000],  # 5
    [0.370,  0.304, 0.0000],   # 6
    [0.370, -0.264, 0.0000],   # 7
    [-0.5427, 0.4877, 0.2535],  # 8
    [0.5427, 0.4877, 0.2591],  # 9
    [0.3050, -0.5790, 0.2515],  # 10
], dtype=float)


# =============================================================================
# Basic utilities
# =============================================================================

def load_camera(camera_json: str) -> Tuple[np.ndarray, int, int]:
    with open(camera_json, "r") as f:
        cam = json.load(f)
    K = np.array(cam["cameraMatrix"], dtype=float)
    W = int(cam["Nu"])
    H = int(cam["Nv"])
    return K, W, H


def normalize_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / n


def R_to_quat_wxyz(Rm: np.ndarray) -> np.ndarray:
    rot = Rotation.from_matrix(np.asarray(Rm, dtype=float))
    q_xyzw = rot.as_quat()  # [x,y,z,w]
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)


def quat_to_R_from_gt(q_raw: np.ndarray, order: str) -> np.ndarray:
    """
    Convert GT quaternion to rotation matrix assuming:
    - order == 'wxyz' : q_raw=[w,x,y,z]
    - order == 'xyzw' : q_raw=[x,y,z,w]
    """
    q_raw = normalize_quat(q_raw)
    if order == "wxyz":
        q_xyzw = np.array(
            [q_raw[1], q_raw[2], q_raw[3], q_raw[0]], dtype=float)
    elif order == "xyzw":
        q_xyzw = np.array(
            [q_raw[0], q_raw[1], q_raw[2], q_raw[3]], dtype=float)
    else:
        raise ValueError(f"Unknown order: {order}")
    return Rotation.from_quat(q_xyzw).as_matrix()


def rot_angle_from_R(R_err: np.ndarray) -> float:
    c = (np.trace(R_err) - 1.0) / 2.0
    c = float(np.clip(c, -1.0, 1.0))
    return float(np.arccos(c))


def project_points(R: np.ndarray, t: np.ndarray, pts3d: np.ndarray, K: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
    proj, _ = cv2.projectPoints(
        np.asarray(pts3d, dtype=np.float32),
        rvec,
        np.asarray(t, dtype=np.float64).reshape(3, 1),
        np.asarray(K, dtype=np.float64),
        None
    )
    return proj.reshape(-1, 2)


def per_keypoint_reproj_error(R: np.ndarray, t: np.ndarray, pts3d: np.ndarray, pts2d: np.ndarray, K: np.ndarray) -> np.ndarray:
    proj = project_points(R, t, pts3d, K)
    err = proj - np.asarray(pts2d, dtype=float)
    return np.sqrt(np.sum(err**2, axis=1))


def reprojection_rmse(R: np.ndarray, t: np.ndarray, pts3d: np.ndarray, pts2d: np.ndarray, K: np.ndarray) -> float:
    e = per_keypoint_reproj_error(R, t, pts3d, pts2d, K)
    return float(np.sqrt(np.mean(e**2))) if e.size else np.nan


def is_cheirality_ok(R: np.ndarray, t: np.ndarray, pts3d: np.ndarray, min_positive_frac: float = 0.9) -> Tuple[bool, float]:
    """
    Camera coordinates: Xc = R*X + t
    Cheirality OK if:
      - t_z > 0
      - fraction of points with Zc>0 >= min_positive_frac
    """
    Xc = (R @ pts3d.T).T + np.asarray(t, float).reshape(1, 3)
    frac_pos = float(np.mean(Xc[:, 2] > 0))
    ok = (float(t[2]) > 0.0) and (frac_pos >= float(min_positive_frac))
    return ok, frac_pos


def basic_stats(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"N": 0}
    return {
        "N": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
    }


def ecdf(arr):
    x = np.asarray(arr, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None, None
    x = np.sort(x)
    y = np.arange(1, x.size + 1) / x.size
    return x, y


def save_boxplot(arr, title, ylabel, outpath):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    plt.figure()
    plt.boxplot([arr], labels=["EPNP+RANSAC+LM"], showfliers=False)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def save_cdf(arr, title, xlabel, outpath):
    x, y = ecdf(arr)
    plt.figure()
    if x is not None:
        plt.plot(x, y, label="EPNP+RANSAC+LM")
        plt.legend()
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("CDF")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def save_bar(value, title, ylabel, outpath):
    plt.figure()
    plt.bar(["EPNP+RANSAC+LM"], [value])
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


# =============================================================================
# YOLO predictions loader
# =============================================================================

def load_yolo_predictions(label_file: Path, W: int, H: int, n_kpts: int = 11):
    """
    Supports:
      A) cls x y w h (x y v)*n
      B) cls x y w h conf (x y v)*n

    If multi-line: chooses the highest bbox conf (if present), else first.
    Keypoints x,y are normalized [0,1] wrt ORIGINAL W,H.
    """
    txt = label_file.read_text().strip()
    if not txt:
        raise ValueError("Empty prediction file")

    lines = txt.splitlines()
    expect_kp = 3 * n_kpts

    best_parts = None
    best_conf = -1.0
    best_kp_start = None

    for line in lines:
        parts = line.split()
        L = len(parts)

        if L == 1 + 4 + 1 + expect_kp:
            bbox_conf = float(parts[5])
            kp_start = 6
        elif L == 1 + 4 + expect_kp:
            bbox_conf = 1.0
            kp_start = 5
        else:
            raise ValueError(f"Unexpected format len={L} in {label_file}")

        if bbox_conf > best_conf:
            best_conf = bbox_conf
            best_parts = parts
            best_kp_start = kp_start

    kp = best_parts[best_kp_start:]
    k2d = np.zeros((n_kpts, 2), dtype=float)
    vis = np.zeros((n_kpts,), dtype=int)

    for i in range(n_kpts):
        x_norm = float(kp[3*i + 0])
        y_norm = float(kp[3*i + 1])
        v = int(float(kp[3*i + 2]))
        u = x_norm * W
        vp = y_norm * H
        k2d[i] = [u, vp]
        vis[i] = v

    return k2d, vis


# =============================================================================
# TopK selection: spread-aware
# =============================================================================

def select_topk_spread(pts3d: np.ndarray, reproj_err: np.ndarray, k: int, pool_mult: int = 2) -> np.ndarray:
    """
    Choose k points among those with low reprojection error, but encourage 3D spread.
    - First take a candidate pool of size pool_mult*k among smallest reproj errors.
    - Greedily add points maximizing the minimum 3D distance to already chosen set.
    """
    reproj_err = np.asarray(reproj_err, float)
    n = int(reproj_err.size)
    k = min(int(k), n)
    if k <= 0:
        return np.array([], dtype=int)

    pool = min(n, max(k, int(pool_mult * k)))
    cand = np.argsort(reproj_err)[:pool]

    chosen = [int(cand[0])]
    while len(chosen) < k:
        chosen_pts = pts3d[chosen]
        best_j = None
        best_score = -1.0
        for j in cand:
            j = int(j)
            if j in chosen:
                continue
            d = np.linalg.norm(chosen_pts - pts3d[j], axis=1)
            score = float(np.min(d))  # maximize min distance
            if score > best_score:
                best_score = score
                best_j = j
        chosen.append(best_j)

    return np.array(chosen, dtype=int)


# =============================================================================
# PnP: EPnP + RANSAC and LM refine
# =============================================================================

def solve_pnp_epnp_ransac(pts2d: np.ndarray,
                          pts3d: np.ndarray,
                          K: np.ndarray,
                          reproj_px: float = 8.0,
                          iters: int = 1500,
                          conf: float = 0.999,
                          flags: int = cv2.SOLVEPNP_EPNP):
    pts2d = np.asarray(pts2d, dtype=np.float32)
    pts3d = np.asarray(pts3d, dtype=np.float32)

    if pts2d.shape[0] < 4:
        return False, None, None, None

    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            objectPoints=pts3d,
            imagePoints=pts2d,
            cameraMatrix=np.asarray(K, dtype=np.float64),
            distCoeffs=None,
            flags=flags,
            reprojectionError=float(reproj_px),
            iterationsCount=int(iters),
            confidence=float(conf),
        )
    except cv2.error:
        return False, None, None, None

    if (not ok) or (inliers is None) or (len(inliers) == 0):
        return False, None, None, None

    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(-1).astype(float)

    mask = np.zeros((pts2d.shape[0],), dtype=bool)
    mask[inliers.reshape(-1)] = True

    return True, R.astype(float), t, mask


def refine_lm_iterative(R_init: np.ndarray,
                        t_init: np.ndarray,
                        pts2d: np.ndarray,
                        pts3d: np.ndarray,
                        K: np.ndarray):
    """
    LM refine using OpenCV SOLVEPNP_ITERATIVE with initial guess (useExtrinsicGuess=True).
    """
    pts2d = np.asarray(pts2d, dtype=np.float32)
    pts3d = np.asarray(pts3d, dtype=np.float32)

    if pts2d.shape[0] < 4:
        return False, None, None

    rvec0, _ = cv2.Rodrigues(np.asarray(R_init, dtype=np.float64))
    tvec0 = np.asarray(t_init, dtype=np.float64).reshape(3, 1)

    try:
        ok, rvec, tvec = cv2.solvePnP(
            pts3d, pts2d, np.asarray(K, dtype=np.float64), None,
            rvec=rvec0, tvec=tvec0,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
    except cv2.error:
        return False, None, None

    if not ok:
        return False, None, None

    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(-1).astype(float)
    return True, R.astype(float), t


# =============================================================================
# GT quaternion convention auto-detect
# =============================================================================

def candidate_errors_for_sample(R_pred: np.ndarray, q_raw: np.ndarray) -> Dict[str, float]:
    """
    Compare a predicted R (tango->vbs, typical from solvePnP) against GT candidates.
    """
    q_raw = np.asarray(q_raw, dtype=float).reshape(4)

    # Candidate A: assume GT is wxyz
    R_vbs2tango_A = quat_to_R_from_gt(q_raw, "wxyz")
    R_tango2vbs_A = R_vbs2tango_A.T

    # Candidate B: assume GT is xyzw
    R_vbs2tango_B = quat_to_R_from_gt(q_raw, "xyzw")
    R_tango2vbs_B = R_vbs2tango_B.T

    return {
        "wxyz_vbs2tango": rot_angle_from_R(R_pred @ R_vbs2tango_A.T),
        "wxyz_tango2vbs": rot_angle_from_R(R_pred @ R_tango2vbs_A.T),
        "xyzw_vbs2tango": rot_angle_from_R(R_pred @ R_vbs2tango_B.T),
        "xyzw_tango2vbs": rot_angle_from_R(R_pred @ R_tango2vbs_B.T),
    }


def pick_best_convention(errs_per_candidate: Dict[str, List[float]]) -> Tuple[str, Dict[str, float]]:
    med = {}
    for k, vals in errs_per_candidate.items():
        v = np.asarray(vals, dtype=float)
        v = v[np.isfinite(v)]
        med[k] = float(np.median(v)) if v.size else float("inf")
    best = min(med, key=med.get)
    return best, med


def build_R_gt(q_raw: np.ndarray, chosen: str) -> np.ndarray:
    """
    chosen: '{order}_{direction}' where:
      order in {wxyz, xyzw}
      direction in {vbs2tango, tango2vbs}
    Returns rotation matrix in the chosen direction.
    """
    order, direction = chosen.split("_", 1)
    R_vbs2tango = quat_to_R_from_gt(q_raw, order)
    if direction == "vbs2tango":
        return R_vbs2tango
    elif direction == "tango2vbs":
        return R_vbs2tango.T
    else:
        raise ValueError(f"Bad chosen convention: {chosen}")


# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(R_gt: np.ndarray, t_true: np.ndarray, R_pred: np.ndarray, t_pred: np.ndarray) -> Tuple[float, float, float, float]:
    t_true = np.asarray(t_true, dtype=float).reshape(3)
    t_pred = np.asarray(t_pred, dtype=float).reshape(3)

    E_t = float(np.linalg.norm(t_true - t_pred))
    denom = float(np.linalg.norm(t_true))
    e_t = float(E_t / denom) if denom > 1e-12 else np.nan

    e_q = rot_angle_from_R(R_pred @ R_gt.T)
    slab = float(e_t + e_q) if np.isfinite(e_t) else np.nan
    return E_t, e_t, e_q, slab


# =============================================================================
# Evaluation loop
# =============================================================================

def evaluate(args):
    K, W, H = load_camera(args.camera)
    with open(args.ground_truth, "r") as f:
        annotations = json.load(f)

    pred_dir = Path(args.predictions)
    out_json = Path(args.output)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    plot_dir = Path(
        args.plot_dir) if args.plot_dir else out_json.parent / (out_json.stem + "_plots")
    plot_dir.mkdir(parents=True, exist_ok=True)

    keep_occluded = not args.only_visible

    # -------------------------------------------------------------------------
    # PASS 1: auto-detect quaternion convention on a subset (fast + robust)
    # -------------------------------------------------------------------------
    errs_per_candidate = {
        "wxyz_vbs2tango": [],
        "wxyz_tango2vbs": [],
        "xyzw_vbs2tango": [],
        "xyzw_tango2vbs": [],
    }

    used = 0
    for ann in annotations:
        stem = Path(ann["filename"]).stem
        lf = pred_dir / f"{stem}.txt"
        if not lf.exists():
            continue
        try:
            k2d_all, vis_all = load_yolo_predictions(
                lf, W, H, n_kpts=len(TANGO_KEYPOINTS))
        except Exception:
            continue

        mask = (vis_all > 0) if keep_occluded else (vis_all == 2)
        if int(mask.sum()) < 4:
            continue

        pts2d = k2d_all[mask]
        pts3d = TANGO_KEYPOINTS[mask]

        ok, R0, t0, inl = solve_pnp_epnp_ransac(
            pts2d, pts3d, K,
            reproj_px=args.ransac_px,
            iters=args.ransac_iters,
            conf=args.ransac_conf,
            flags=cv2.SOLVEPNP_EPNP
        )
        if not ok:
            continue

        q_raw = np.array(ann["q_vbs2tango_true"], dtype=float)
        cand = candidate_errors_for_sample(R0, q_raw)
        for k, v in cand.items():
            errs_per_candidate[k].append(v)

        used += 1
        if used >= args.auto_samples:
            break

    chosen, medians = pick_best_convention(errs_per_candidate)

    print("\nAUTO-DETECT quaternion convention (min median e_q on subset):")
    for k, m in sorted(medians.items(), key=lambda kv: kv[1]):
        print(f"  {k:16s}  median={m:.6f} rad")
    print(f"--> CHOSEN: {chosen}\n")

    # -------------------------------------------------------------------------
    # PASS 2: evaluation
    # -------------------------------------------------------------------------
    Et_list, et_list, eq_list, slab_list = [], [], [], []
    rmse_topk_list, rmse_inl_list, rmse_valid_list = [], [], []
    tz_list, fracpos_inl_list, fracpos_topk_list = [], [], []

    t_ransac_list, t_refine_list = [], []

    missing_pred = 0
    skipped_few = 0
    attempted = 0
    failed = 0
    failed_cheirality = 0

    detailed = []

    for ann in annotations:
        image_id = ann["filename"]
        stem = Path(image_id).stem
        lf = pred_dir / f"{stem}.txt"
        if not lf.exists():
            missing_pred += 1
            continue

        # GT
        q_raw = np.array(ann["q_vbs2tango_true"], dtype=float).reshape(4)
        R_gt = build_R_gt(q_raw, chosen)
        t_true = np.array(ann["r_Vo2To_vbs_true"], dtype=float).reshape(3)

        # Predictions
        try:
            k2d_all, vis_all = load_yolo_predictions(
                lf, W, H, n_kpts=len(TANGO_KEYPOINTS))
        except Exception:
            failed += 1
            continue

        mask = (vis_all > 0) if keep_occluded else (vis_all == 2)
        n_valid = int(mask.sum())
        if n_valid < 4:
            skipped_few += 1
            continue

        pts2d_valid = k2d_all[mask]
        pts3d_valid = TANGO_KEYPOINTS[mask]

        attempted += 1

        # 1) EPnP + RANSAC
        tr0 = time.perf_counter()
        ok, R0, t0v, inl_mask = solve_pnp_epnp_ransac(
            pts2d_valid, pts3d_valid, K,
            reproj_px=args.ransac_px,
            iters=args.ransac_iters,
            conf=args.ransac_conf,
            flags=cv2.SOLVEPNP_EPNP
        )
        tr1 = time.perf_counter()
        t_ransac_list.append(tr1 - tr0)

        if not ok:
            failed += 1
            continue

        inl_idx = np.where(inl_mask)[0]
        n_inl = int(inl_idx.size)
        if n_inl < 4:
            failed += 1
            continue

        pts2d_inl = pts2d_valid[inl_idx]
        pts3d_inl = pts3d_valid[inl_idx]

        # Cheirality check on inliers (hard gate)
        ok_ch0, frac_ch0 = is_cheirality_ok(
            R0, t0v, pts3d_inl, min_positive_frac=args.cheirality_frac)
        if not ok_ch0:
            failed_cheirality += 1
            failed += 1
            continue

        # 2) Decide set for refine:
        #    - if --no_topk: use all inliers
        #    - else: use spread-aware TopK among inliers
        if args.no_topk:
            pts2d_fit = pts2d_inl
            pts3d_fit = pts3d_inl
            sel_local = np.arange(n_inl, dtype=int)
            e_inl = per_keypoint_reproj_error(R0, t0v, pts3d_inl, pts2d_inl, K)
        else:
            if n_inl < args.min_k:
                failed += 1
                continue
            Ksel = min(int(args.topk), n_inl)
            if Ksel < int(args.min_k):
                failed += 1
                continue

            e_inl = per_keypoint_reproj_error(R0, t0v, pts3d_inl, pts2d_inl, K)
            sel_local = select_topk_spread(
                pts3d_inl, e_inl, Ksel, pool_mult=args.pool_mult)

            pts2d_fit = pts2d_inl[sel_local]
            pts3d_fit = pts3d_inl[sel_local]

        # 3) LM refine (OpenCV ITERATIVE)
        tf0 = time.perf_counter()
        okf, R1, t1v = refine_lm_iterative(R0, t0v, pts2d_fit, pts3d_fit, K)
        tf1 = time.perf_counter()
        t_refine_list.append(tf1 - tf0)

        if not okf:
            R1, t1v = R0, t0v

        # Cheirality check after refine on the fit-set, fallback to R0 if violated
        ok_ch1, frac_ch1 = is_cheirality_ok(
            R1, t1v, pts3d_fit, min_positive_frac=args.cheirality_frac)
        if not ok_ch1:
            R1, t1v = R0, t0v
            ok_ch1, frac_ch1 = ok_ch0, frac_ch0

        # Metrics
        E_t, e_t, e_q, slab = compute_metrics(R_gt, t_true, R1, t1v)

        # RMSE on different sets
        rmse_fit = reprojection_rmse(R1, t1v, pts3d_fit,   pts2d_fit,   K)
        rmse_inl = reprojection_rmse(R1, t1v, pts3d_inl,   pts2d_inl,   K)
        rmse_valid = reprojection_rmse(R1, t1v, pts3d_valid, pts2d_valid, K)

        Et_list.append(E_t)
        et_list.append(e_t)
        eq_list.append(e_q)
        slab_list.append(slab)

        rmse_topk_list.append(rmse_fit)
        rmse_inl_list.append(rmse_inl)
        rmse_valid_list.append(rmse_valid)

        tz_list.append(float(t1v[2]))
        fracpos_inl_list.append(frac_ch0)
        fracpos_topk_list.append(frac_ch1)

        detailed.append({
            "filename": image_id,
            "chosen_gt_convention": chosen,

            "num_valid_kpts": int(n_valid),
            "num_inliers_ransac": int(n_inl),
            "fit_set_size": int(pts2d_fit.shape[0]),
            "no_topk": bool(args.no_topk),

            "ransac_reproj_px": float(args.ransac_px),
            "t_pred": np.asarray(t1v, dtype=float).reshape(3).tolist(),
            "q_pred_wxyz": R_to_quat_wxyz(R1).tolist(),

            "t_z": float(t1v[2]),
            "cheirality_frac_pos_inliers": float(frac_ch0),
            "cheirality_frac_pos_fit": float(frac_ch1),

            "E_t_m": float(E_t),
            "e_t": float(e_t) if np.isfinite(e_t) else None,
            "e_q_rad": float(e_q),
            "SLAB": float(slab) if np.isfinite(slab) else None,

            "RMSE_fit_px": float(rmse_fit),
            "RMSE_inliers_px": float(rmse_inl),
            "RMSE_valid_px": float(rmse_valid),

            "inlier_reproj_err_px": e_inl.tolist(),
            "fit_sel_local": sel_local.tolist(),
        })

    # -------------------------------------------------------------------------
    # Summary + prints + JSON + plots
    # -------------------------------------------------------------------------
    total = len(annotations)
    success = len(detailed)
    failure_rate = float(failed) / float(attempted) if attempted > 0 else 0.0

    Et = np.asarray(Et_list, float)
    eq = np.asarray(eq_list, float)
    etv = np.asarray(et_list, float)
    sl = np.asarray(slab_list, float)
    rm_fit = np.asarray(rmse_topk_list, float)
    rm_inl = np.asarray(rmse_inl_list, float)
    rm_val = np.asarray(rmse_valid_list, float)

    etv = etv[np.isfinite(etv)]
    slv = sl[np.isfinite(sl)]

    print("=" * 90)
    print("FINAL SUMMARY (EPNP+RANSAC + (TopK spread-aware) + LM)")
    print("=" * 90)
    print(f"total_images:          {total}")
    print(f"missing_predictions:   {missing_pred}")
    print(f"skipped_few_keypoints: {skipped_few}")
    print(f"attempted:             {attempted}")
    print(f"failed:                {failed}")
    print(f"failed_cheirality:     {failed_cheirality}")
    print(f"successful:            {success}")
    print(f"failure_rate:          {failure_rate:.4f}")
    print(f"chosen_gt_convention:  {chosen}")
    print(f"no_topk:               {args.no_topk}")
    print("=" * 90)

    if success > 0:
        print("\nMETRICS:")
        print(
            f"E_t [m]   : mean={Et.mean():.6f}  med={np.median(Et):.6f}  p90={np.percentile(Et, 90):.6f}")
        print(
            f"e_t [-]   : mean={etv.mean():.6f}  med={np.median(etv):.6f}  p90={np.percentile(etv, 90):.6f}")
        print(
            f"e_q [rad] : mean={eq.mean():.6f}  med={np.median(eq):.6f}  p90={np.percentile(eq, 90):.6f}")
        print(
            f"SLAB [-]  : mean={slv.mean():.6f}  med={np.median(slv):.6f}  p90={np.percentile(slv, 90):.6f}")

        print("\nRMSE (px):")
        print(
            f"RMSE_fit   : mean={rm_fit.mean():.3f}  med={np.median(rm_fit):.3f}  p90={np.percentile(rm_fit, 90):.3f}")
        print(
            f"RMSE_inlier: mean={rm_inl.mean():.3f}  med={np.median(rm_inl):.3f}  p90={np.percentile(rm_inl, 90):.3f}")
        print(
            f"RMSE_valid : mean={rm_val.mean():.3f}  med={np.median(rm_val):.3f}  p90={np.percentile(rm_val, 90):.3f}")

        tz = np.asarray(tz_list, float)
        frac0 = np.asarray(fracpos_inl_list, float)
        frac1 = np.asarray(fracpos_topk_list, float)
        print("\nCHEIRALITY diagnostics:")
        print(
            f"t_z:   mean={tz.mean():.3f}  med={np.median(tz):.3f}  p10={np.percentile(tz, 10):.3f}")
        print(
            f"frac_pos (inliers): mean={frac0.mean():.3f}  med={np.median(frac0):.3f}")
        print(
            f"frac_pos (fitset) : mean={frac1.mean():.3f}  med={np.median(frac1):.3f}")

    # Save JSON
    summary = {
        "method": "EPNP_RANSAC_(TopK_spread)_LM_FULL",
        "chosen_gt_convention": chosen,
        "auto_detect_medians_rad": medians,
        "params": {
            "ransac_px": float(args.ransac_px),
            "ransac_iters": int(args.ransac_iters),
            "ransac_conf": float(args.ransac_conf),
            "topk": int(args.topk),
            "min_k": int(args.min_k),
            "only_visible": bool(args.only_visible),
            "no_topk": bool(args.no_topk),
            "pool_mult": int(args.pool_mult),
            "cheirality_frac": float(args.cheirality_frac),
            "auto_samples": int(args.auto_samples),
        },
        "counts": {
            "total_images": int(total),
            "missing_predictions": int(missing_pred),
            "skipped_few_keypoints": int(skipped_few),
            "attempted": int(attempted),
            "failed": int(failed),
            "failed_cheirality": int(failed_cheirality),
            "successful": int(success),
            "failure_rate": float(failure_rate),
        },
        "E_t_m": basic_stats(Et_list),
        "e_t": basic_stats(et_list),
        "e_q_rad": basic_stats(eq_list),
        "SLAB": basic_stats(slab_list),
        "RMSE_fit_px": basic_stats(rmse_topk_list),
        "RMSE_inliers_px": basic_stats(rmse_inl_list),
        "RMSE_valid_px": basic_stats(rmse_valid_list),
        "t_z": basic_stats(tz_list),
        "cheirality_frac_pos_inliers": basic_stats(fracpos_inl_list),
        "cheirality_frac_pos_fit": basic_stats(fracpos_topk_list),
        "timing_ransac_sec": basic_stats(t_ransac_list),
        "timing_refine_sec": basic_stats(t_refine_list),
        "detailed_results": detailed,
    }

    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[OK] Saved JSON: {out_json}")

    # Plots
    save_bar(failure_rate, "Failure rate", "Failure rate",
             plot_dir / "bar_failrate.png")
    if success > 0:
        save_boxplot(eq, "Rotation error e_q",
                     "e_q [rad]", plot_dir / "boxplot_e_q_rad.png")
        save_boxplot(Et, "Translation error E_t",
                     "E_t [m]", plot_dir / "boxplot_E_t_m.png")

        save_boxplot(rm_fit, "RMSE (fit set)",
                     "RMSE [px]", plot_dir / "boxplot_RMSE_fit_px.png")
        save_boxplot(rm_inl, "RMSE (RANSAC inliers)",
                     "RMSE [px]", plot_dir / "boxplot_RMSE_inliers_px.png")
        save_boxplot(rm_val, "RMSE (all valid)",
                     "RMSE [px]", plot_dir / "boxplot_RMSE_valid_px.png")

        save_cdf(eq, "Rotation error e_q CDF",
                 "e_q [rad]", plot_dir / "cdf_e_q_rad.png")
        save_cdf(Et, "Translation error E_t CDF",
                 "E_t [m]", plot_dir / "cdf_E_t_m.png")

        save_cdf(rm_fit, "RMSE fit CDF",
                 "RMSE [px]", plot_dir / "cdf_RMSE_fit_px.png")
        save_cdf(rm_inl, "RMSE inliers CDF",
                 "RMSE [px]", plot_dir / "cdf_RMSE_inliers_px.png")
        save_cdf(rm_val, "RMSE valid CDF",
                 "RMSE [px]", plot_dir / "cdf_RMSE_valid_px.png")

    print(f"[OK] Plots saved in: {plot_dir.resolve()}")


# =============================================================================
# Main
# =============================================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", required=True)
    p.add_argument("--ground_truth", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--plot_dir", default=None)

    p.add_argument("--only_visible", action="store_true",
                   help="Use only vis==2 points")
    p.add_argument("--no_topk", action="store_true",
                   help="Do NOT TopK: use all RANSAC inliers for refine")

    p.add_argument("--ransac_px", type=float, default=8.0,
                   help="RANSAC reprojection threshold [px]")
    p.add_argument("--ransac_iters", type=int, default=1500)
    p.add_argument("--ransac_conf", type=float, default=0.999)

    p.add_argument("--topk", type=int, default=8,
                   help="TopK used for refine (if not --no_topk)")
    p.add_argument("--min_k", type=int, default=6,
                   help="Minimum inliers required to do TopK")
    p.add_argument("--pool_mult", type=int, default=2,
                   help="Candidate pool multiplier for spread-aware selection")

    p.add_argument("--cheirality_frac", type=float, default=0.9,
                   help="Min fraction of points with Zc>0")
    p.add_argument("--auto_samples", type=int, default=400,
                   help="Samples used for GT convention auto-detect")

    args = p.parse_args()
    if args.topk < 4:
        raise ValueError("--topk must be >= 4")
    if args.min_k < 4:
        raise ValueError("--min_k must be >= 4")
    evaluate(args)


if __name__ == "__main__":
    main()
