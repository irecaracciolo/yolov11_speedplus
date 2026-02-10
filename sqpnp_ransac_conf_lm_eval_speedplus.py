#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SPEED+ evaluation (ALIGNED):
YOLO keypoints -> PnP RANSAC (EPnP) -> SQPNP (inliers) -> pseudo-confidence from reprojection
-> weighted LM refine (optional + retrim + accept gating) -> metrics + timing.

Alignment goals:
- Robust GT quaternion convention auto-detect (order + direction).
- Rotation error e_q computed from matrices with consistent frames:
    solvePnP returns R_pred = TANGO -> VBS
    build R_gt as TANGO -> VBS
    e_q = angle( R_pred.T @ R_gt.T )
- Avoid quaternion-dot pitfalls.

NEW (this version):
- Adds total timing (seconds) per stage and for the whole PnP stage:
    total_sec = sum(per-sample times)
- Adds wall-clock time for the full evaluation run (optional but useful).
- Stores totals in the output JSON under summary["timing"].
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import matplotlib
matplotlib.use("Agg")


def rmse_reproj(R, t, pts3d, pts2d, K, dist=None):
    import numpy as np
    import cv2

    rvec, _ = cv2.Rodrigues(R)
    proj, _ = cv2.projectPoints(
        pts3d.reshape(-1, 1, 3).astype(np.float64),
        rvec.astype(np.float64),
        t.reshape(3, 1).astype(np.float64),
        K.astype(np.float64),
        dist
    )
    proj = proj.reshape(-1, 2)
    err = proj - pts2d
    return float(np.sqrt(np.mean(np.sum(err**2, axis=1))))


# =============================================================================
# Tango keypoints (TANGO/body frame, meters)
# =============================================================================
TANGO_KEYPOINTS = np.array([
    [-0.370, -0.385, 0.3215],
    [-0.370,  0.385, 0.3215],
    [0.370,  0.385, 0.3215],
    [0.370, -0.385, 0.3215],
    [-0.370, -0.264, 0.0000],
    [-0.370,  0.304, 0.0000],
    [0.370,  0.304, 0.0000],
    [0.370, -0.264, 0.0000],
    [-0.5427, 0.4877, 0.2535],
    [0.5427, 0.4877, 0.2591],
    [0.3050, -0.5790, 0.2515],
], dtype=float)


# =============================================================================
# Camera + GT parsing
# =============================================================================
def load_camera(camera_json: str) -> Tuple[np.ndarray, int, int]:
    with open(camera_json, "r") as f:
        cam = json.load(f)
    K = np.array(cam["cameraMatrix"], dtype=float)
    W = int(cam["Nu"])
    H = int(cam["Nv"])
    return K, W, H


def _get_first_key(d: Dict[str, Any], keys: List[str]):
    for k in keys:
        if k in d:
            return d[k]
    raise KeyError(f"None of these keys found in annotation: {keys}")


def parse_filename(ann: Dict[str, Any]) -> str:
    return str(_get_first_key(ann, ["filename", "image", "img", "name"]))


def parse_gt_pose_raw(ann: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    q = np.array(_get_first_key(
        ann, ["q_vbs2tango_true", "q_vbs2tango"]), dtype=float)
    t = np.array(_get_first_key(
        ann, ["r_Vo2To_vbs_true", "r_Vo2To_vbs"]), dtype=float)
    return q, t


# =============================================================================
# YOLO txt parsing
# =============================================================================
def load_yolo_predictions(label_file: Path, W: int, H: int, n_kpts: int = 11):
    """
    Expected YOLO txt format (single line):
      class xc yc w h (x y v)*N
    where x,y normalized in [0,1]. v in {0,1,2}.
    Returns:
      k2d_px: (N,2) in pixels
      vis:    (N,) int
    """
    txt = label_file.read_text().strip()
    if not txt:
        raise ValueError("Empty label file")

    parts = txt.splitlines()[0].strip().split()

    need = 1 + 4 + 3 * n_kpts
    if len(parts) != need:
        raise ValueError(
            f"Unexpected YOLO label length={len(parts)} expected={need} in {label_file}")

    kp = parts[5:]
    k2d = np.zeros((n_kpts, 2), dtype=float)
    vis = np.zeros((n_kpts,), dtype=int)

    # NOTE: aligned choice: use W and H (not W-1/H-1)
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
# Rotation / metrics helpers (ALIGNED)
# =============================================================================
def normalize_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float).reshape(-1)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / n


def quat_to_R_from_gt(q_raw, order: str) -> np.ndarray:
    """
    Convert quaternion to rotation matrix as given.
    order:
      - "wxyz": q_raw = [w,x,y,z]
      - "xyzw": q_raw = [x,y,z,w]
    """
    q_raw = normalize_quat(q_raw)
    if order == "wxyz":
        q_xyzw = np.array(
            [q_raw[1], q_raw[2], q_raw[3], q_raw[0]], dtype=float)
    elif order == "xyzw":
        q_xyzw = np.array(
            [q_raw[0], q_raw[1], q_raw[2], q_raw[3]], dtype=float)
    else:
        raise ValueError(order)
    return Rotation.from_quat(q_xyzw).as_matrix()


def R_to_quat_wxyz(Rm: np.ndarray) -> np.ndarray:
    rot = Rotation.from_matrix(np.asarray(Rm, dtype=float))
    q_xyzw = rot.as_quat()  # [x,y,z,w]
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)


def rot_angle_from_R(R_err: np.ndarray) -> float:
    c = (np.trace(R_err) - 1.0) / 2.0
    c = float(np.clip(c, -1.0, 1.0))
    return float(np.arccos(c))


def build_R_gt(q_raw, chosen: str) -> np.ndarray:
    """
    chosen: "wxyz_vbs2tango", "xyzw_tango2vbs", ...
    Returns R_gt as TANGO -> VBS (to match solvePnP output).
    """
    order, direction = chosen.split("_", 1)
    R_vbs2tango = quat_to_R_from_gt(q_raw, order)
    if direction == "vbs2tango":
        return R_vbs2tango.T
    elif direction == "tango2vbs":
        return R_vbs2tango
    else:
        raise ValueError(chosen)


def compute_metrics_aligned(R_gt_tango2vbs: np.ndarray, t_true_vbs: np.ndarray,
                            R_pred_tango2vbs: np.ndarray, t_pred_vbs: np.ndarray):
    t_true = np.asarray(t_true_vbs, dtype=float).reshape(3)
    t_pred = np.asarray(t_pred_vbs, dtype=float).reshape(3)

    E_t = float(np.linalg.norm(t_true - t_pred))
    denom = float(np.linalg.norm(t_true))
    e_t = float(E_t / denom) if denom > 1e-12 else np.nan

    # ALIGNED
    e_q = rot_angle_from_R(R_pred_tango2vbs.T @ R_gt_tango2vbs.T)

    slab = float(e_t + e_q) if np.isfinite(e_t) else np.nan
    return E_t, e_t, e_q, slab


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


def reprojection_rmse(R: np.ndarray, t: np.ndarray, pts3d: np.ndarray, pts2d: np.ndarray, K: np.ndarray) -> float:
    proj = project_points(R, t, pts3d, K)
    err = proj - np.asarray(pts2d, dtype=float)
    return float(np.sqrt(np.mean(np.sum(err**2, axis=1))))


def per_keypoint_reproj_error(R: np.ndarray, t: np.ndarray, pts3d: np.ndarray, pts2d: np.ndarray, K: np.ndarray) -> np.ndarray:
    proj = project_points(R, t, pts3d, K)
    err = proj - np.asarray(pts2d, dtype=float)
    return np.sqrt(np.sum(err**2, axis=1))


# =============================================================================
# Auto-detect GT convention (order + direction)
# =============================================================================
def candidate_errors_for_sample(R_pred, q_raw):
    q_raw = np.asarray(q_raw, dtype=float).reshape(-1)

    # wxyz
    R_vbs2tango_A = quat_to_R_from_gt(q_raw, "wxyz")
    R_tango2vbs_A = R_vbs2tango_A.T

    # xyzw
    R_vbs2tango_B = quat_to_R_from_gt(q_raw, "xyzw")
    R_tango2vbs_B = R_vbs2tango_B.T

    errs = {
        "wxyz_vbs2tango": rot_angle_from_R(R_pred.T @ R_tango2vbs_A.T),
        "wxyz_tango2vbs": rot_angle_from_R(R_pred.T @ R_vbs2tango_A.T),
        "xyzw_vbs2tango": rot_angle_from_R(R_pred.T @ R_tango2vbs_B.T),
        "xyzw_tango2vbs": rot_angle_from_R(R_pred.T @ R_vbs2tango_B.T),
    }
    return errs


def pick_best_convention(errs_per_candidate):
    med = {}
    for k, vals in errs_per_candidate.items():
        v = np.asarray(vals, dtype=float)
        v = v[np.isfinite(v)]
        med[k] = float(np.median(v)) if v.size else float("inf")
    best = min(med, key=med.get)
    return best, med


# =============================================================================
# Selection / pseudo-confidence / weighting
# =============================================================================
@dataclass
class RefineConfig:
    min_kpts_for_pnp: int = 4
    min_kpts_for_refine: int = 6

    # RANSAC
    ransac_reproj_px: float = 12.0
    ransac_iters: int = 1500
    ransac_conf: float = 0.999
    min_inliers: int = 6

    # pseudo-confidence
    conf_sigma_px: float = 10.0
    conf_min: float = 0.05

    # visibility weights
    w_vis2: float = 1.0
    w_vis1: float = 0.6

    # LM refine
    loss: str = "huber"
    huber_delta_px: float = 3.0
    max_nfev: int = 30

    # retrim
    do_retrim: bool = True
    trim_frac: float = 0.20
    min_after_trim: int = 6

    # acceptance
    accept_eps_rmse: float = 1e-4


def choose_vis_indices(vis: np.ndarray) -> np.ndarray:
    vis = np.asarray(vis, dtype=int)
    idx2 = np.where(vis == 2)[0]
    idx1 = np.where(vis == 1)[0]
    return np.concatenate([idx2, idx1], axis=0)


def pseudo_conf_from_errors(err_px: np.ndarray, sigma_px: float, conf_min: float) -> np.ndarray:
    e = np.asarray(err_px, dtype=float)
    sigma = max(float(sigma_px), 1e-6)
    c = np.exp(- (e / sigma) ** 2)
    return np.clip(c, conf_min, 1.0)


def weights_from_vis_and_conf(vis: np.ndarray, conf: np.ndarray, cfg: RefineConfig) -> np.ndarray:
    vis = np.asarray(vis, dtype=int)
    conf = np.asarray(conf, dtype=float)

    wv = np.ones_like(conf, dtype=float)
    wv[vis == 2] = cfg.w_vis2
    wv[vis == 1] = cfg.w_vis1

    w = wv * (conf ** 2)
    w = np.clip(w, 1e-6, None)
    return np.sqrt(w).reshape(-1, 1)


# =============================================================================
# PnP solvers
# =============================================================================
def solve_pnp_ransac(pts2d: np.ndarray, pts3d: np.ndarray, K: np.ndarray, cfg: RefineConfig):
    pts2d = np.asarray(pts2d, dtype=np.float32)
    pts3d = np.asarray(pts3d, dtype=np.float32)

    if pts2d.shape[0] < cfg.min_kpts_for_pnp:
        return False, None, None, None

    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            objectPoints=pts3d,
            imagePoints=pts2d,
            cameraMatrix=np.asarray(K, dtype=np.float64),
            distCoeffs=None,
            flags=cv2.SOLVEPNP_EPNP,
            reprojectionError=float(cfg.ransac_reproj_px),
            iterationsCount=int(cfg.ransac_iters),
            confidence=float(cfg.ransac_conf),
        )
    except cv2.error:
        return False, None, None, None

    if not ok or inliers is None or len(inliers) == 0:
        return False, None, None, None

    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(-1).astype(float)

    mask = np.zeros((pts2d.shape[0],), dtype=bool)
    mask[inliers.reshape(-1)] = True
    return True, R.astype(float), t, mask


def solve_pnp_sqpnp(pts2d: np.ndarray, pts3d: np.ndarray, K: np.ndarray):
    pts2d = np.asarray(pts2d, dtype=np.float32)
    pts3d = np.asarray(pts3d, dtype=np.float32)

    if pts2d.shape[0] < 4:
        return False, None, None

    try:
        ok, rvec, tvec = cv2.solvePnP(
            pts3d, pts2d, np.asarray(K, dtype=np.float64), None,
            flags=cv2.SOLVEPNP_SQPNP
        )
    except cv2.error:
        return False, None, None

    if not ok:
        return False, None, None

    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(-1).astype(float)
    return True, R.astype(float), t


# =============================================================================
# Weighted LM refinement (reprojection)
# =============================================================================
def refine_pose_lm_weighted(R0: np.ndarray, t0: np.ndarray,
                            K: np.ndarray,
                            pts3d: np.ndarray,
                            pts2d: np.ndarray,
                            vis: np.ndarray,
                            conf: np.ndarray,
                            cfg: RefineConfig):
    n = pts2d.shape[0]
    if n < cfg.min_kpts_for_refine:
        return False, R0, t0, {"reason": "too_few_points_for_refine", "N": int(n)}

    sw = weights_from_vis_and_conf(vis, conf, cfg)  # (N,1)

    rvec0, _ = cv2.Rodrigues(np.asarray(R0, dtype=np.float64))
    rvec0 = rvec0.reshape(3).astype(float)
    tvec0 = np.asarray(t0, dtype=float).reshape(3)

    pts3d_f = np.asarray(pts3d, dtype=np.float32)
    pts2d_f = np.asarray(pts2d, dtype=float)

    def residuals(p):
        rvec = p[0:3].reshape(3, 1).astype(np.float64)
        tvec = p[3:6].reshape(3, 1).astype(np.float64)
        proj, _ = cv2.projectPoints(
            pts3d_f,
            rvec,
            tvec,
            np.asarray(K, dtype=np.float64),
            None
        )
        proj = proj.reshape(-1, 2)
        res = (proj - pts2d_f) * sw
        return res.reshape(-1)

    p0 = np.concatenate([rvec0, tvec0], axis=0)

    sol = least_squares(
        residuals,
        p0,
        method="trf",
        loss=cfg.loss,
        f_scale=cfg.huber_delta_px,
        max_nfev=cfg.max_nfev,
        verbose=0,
    )

    rvec_ref = sol.x[0:3].reshape(3, 1).astype(np.float64)
    tvec_ref = sol.x[3:6].reshape(3, 1).astype(np.float64)

    R_ref, _ = cv2.Rodrigues(rvec_ref)
    t_ref = tvec_ref.reshape(-1).astype(float)

    info = {
        "success": bool(sol.success),
        "status": int(sol.status),
        "nfev": int(sol.nfev),
        "cost": float(sol.cost),
        "message": str(sol.message),
        "N": int(n),
    }
    return bool(sol.success), R_ref.astype(float), t_ref, info


def retrim_keep_best(R: np.ndarray, t: np.ndarray, pts3d: np.ndarray, pts2d: np.ndarray, K: np.ndarray,
                     keep_frac: float, min_keep: int):
    e = per_keypoint_reproj_error(R, t, pts3d, pts2d, K)
    n = e.size
    k = int(np.floor(n * keep_frac))
    k = max(k, min_keep)
    k = min(k, n)
    order = np.argsort(e)
    keep_idx = order[:k]
    return keep_idx, e


# =============================================================================
# Printing helpers + stats
# =============================================================================
def _finite(a):
    a = np.asarray(a, dtype=float)
    return a[np.isfinite(a)]


def fmt_stats_line(name: str, arr, unit: str = "") -> str:
    a = _finite(arr)
    if a.size == 0:
        return f"{name}: N=0"
    mean = float(np.mean(a))
    med = float(np.median(a))
    p90 = float(np.percentile(a, 90))
    u = f" {unit}" if unit else ""
    return f"{name}: N={a.size}  mean={mean:.6g}{u}  median={med:.6g}{u}  p90={p90:.6g}{u}"


def fmt_timing_line(label: str, times_sec) -> str:
    t = _finite(times_sec)
    if t.size == 0:
        return f"{label}: N=0"
    t_ms = t * 1000.0
    mean_ms = float(np.mean(t_ms))
    med_ms = float(np.median(t_ms))
    p90_ms = float(np.percentile(t_ms, 90))
    fps_mean = 1000.0 / mean_ms if mean_ms > 0 else float("inf")
    fps_med = 1000.0 / med_ms if med_ms > 0 else float("inf")
    return (
        f"{label}: N={t.size}  "
        f"mean={mean_ms:.3f} ms ({fps_mean:.2f} FPS)  "
        f"median={med_ms:.3f} ms ({fps_med:.2f} FPS)  "
        f"p90={p90_ms:.3f} ms"
    )


def stats_dict(arr):
    a = _finite(arr)
    if a.size == 0:
        return {"N": 0}
    return {"N": int(a.size), "mean": float(np.mean(a)), "median": float(np.median(a)), "p90": float(np.percentile(a, 90))}


def total_time_stats(times_sec):
    """
    Total time aggregation for per-sample timings.

    Returns dict with:
      - N
      - total_sec
      - mean_sec
    """
    t = _finite(times_sec)
    if t.size == 0:
        return {"N": 0, "total_sec": 0.0, "mean_sec": None}
    return {"N": int(t.size), "total_sec": float(np.sum(t)), "mean_sec": float(np.mean(t))}


# =============================================================================
# Evaluation loop
# =============================================================================
def evaluate(args):
    eval_wall_t0 = time.perf_counter()

    K, W, H = load_camera(args.camera)
    with open(args.ground_truth, "r") as f:
        annotations = json.load(f)

    pred_dir = Path(args.predictions)
    out_json = Path(args.output)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    cfg = RefineConfig(
        min_kpts_for_pnp=4,
        min_kpts_for_refine=args.refine_min_kpts,
        ransac_reproj_px=args.ransac_reproj_px,
        ransac_iters=args.ransac_iters,
        ransac_conf=args.ransac_conf,
        min_inliers=args.min_inliers,
        conf_sigma_px=args.conf_sigma_px,
        conf_min=args.conf_min,
        w_vis2=args.w_vis2,
        w_vis1=args.w_vis1,
        loss=args.refine_loss,
        huber_delta_px=args.refine_huber_delta,
        max_nfev=args.refine_max_nfev,
        do_retrim=(not args.no_retrim),
        trim_frac=args.trim_frac,
        min_after_trim=args.min_after_trim,
        accept_eps_rmse=args.accept_eps,
    )

    # ------------------------------------------------------------------
    # Pass 1: auto-detect GT quaternion convention
    # ------------------------------------------------------------------
    candidates = ["wxyz_vbs2tango", "wxyz_tango2vbs",
                  "xyzw_vbs2tango", "xyzw_tango2vbs"]
    errs_per_candidate = {k: [] for k in candidates}

    used = 0
    for ann in annotations:
        filename = parse_filename(ann)
        stem = Path(filename).stem
        label_path = pred_dir / f"{stem}.txt"
        if not label_path.exists():
            continue

        try:
            q_raw, _t_true = parse_gt_pose_raw(ann)
            k2d_all, vis_all = load_yolo_predictions(
                label_path, W, H, n_kpts=len(TANGO_KEYPOINTS))
        except Exception:
            continue

        idx_vis = choose_vis_indices(vis_all)
        if idx_vis.size < cfg.min_kpts_for_pnp:
            continue

        pts2d_vis = k2d_all[idx_vis]
        pts3d_vis = TANGO_KEYPOINTS[idx_vis]

        okr, Rr, trv, inl_mask = solve_pnp_ransac(pts2d_vis, pts3d_vis, K, cfg)
        if not okr:
            continue
        idx_inl_local = np.where(inl_mask)[0]
        if idx_inl_local.size < cfg.min_inliers:
            continue
        pts2d_inl = pts2d_vis[idx_inl_local]
        pts3d_inl = pts3d_vis[idx_inl_local]
        oks, R_pred, _t_pred = solve_pnp_sqpnp(pts2d_inl, pts3d_inl, K)
        if not oks:
            continue

        cand = candidate_errors_for_sample(R_pred, q_raw)
        for k, v in cand.items():
            errs_per_candidate[k].append(v)

        used += 1
        if used >= args.auto_samples:
            break

    chosen_conv, medians = pick_best_convention(errs_per_candidate)
    print("\nAUTO-DETECT quaternion convention (min median e_q on subset):")
    for k, m in sorted(medians.items(), key=lambda kv: kv[1]):
        print(f"  {k:16s}  median={m:.6f} rad")
    print(f"--> CHOSEN: {chosen_conv}\n")

    # ------------------------------------------------------------------
    # Pass 2: evaluation
    # ------------------------------------------------------------------
    Et_pre, et_pre, eq_pre, slab_pre, rmse_pre = [], [], [], [], []
    Et_fin, et_fin, eq_fin, slab_fin, rmse_fin = [], [], [], [], []

    t_ransac, t_sqpnp, t_ref = [], [], []

    n_vis_list, n_inl_list, n_after_trim_list = [], [], []

    missing_pred = 0
    skipped = 0
    attempted = 0
    failed_ransac = 0
    failed_sqpnp = 0
    refined_ok = 0
    refined_accepted = 0

    results = []

    for ann in annotations:
        filename = parse_filename(ann)
        base = Path(filename).name
        stem = Path(base).stem

        label_path = pred_dir / f"{stem}.txt"
        if not label_path.exists():
            missing_pred += 1
            continue

        try:
            q_raw, t_true = parse_gt_pose_raw(ann)
            R_gt = build_R_gt(q_raw, chosen_conv)  # TANGO->VBS
        except Exception:
            skipped += 1
            continue

        try:
            k2d_all, vis_all = load_yolo_predictions(
                label_path, W, H, n_kpts=len(TANGO_KEYPOINTS))
        except Exception:
            skipped += 1
            continue

        idx_vis = choose_vis_indices(vis_all)
        if idx_vis.size < cfg.min_kpts_for_pnp:
            skipped += 1
            continue
        n_vis_list.append(int(idx_vis.size))

        pts2d_vis = k2d_all[idx_vis]
        pts3d_vis = TANGO_KEYPOINTS[idx_vis]

        attempted += 1

        # --- RANSAC ---
        tr0 = time.perf_counter()
        okr, Rr, trv, inl_mask = solve_pnp_ransac(pts2d_vis, pts3d_vis, K, cfg)
        tr1 = time.perf_counter()
        t_ransac.append(tr1 - tr0)
        if not okr:
            failed_ransac += 1
            continue

        idx_inl_local = np.where(inl_mask)[0]
        n_inl = int(idx_inl_local.size)
        n_inl_list.append(n_inl)
        if n_inl < cfg.min_inliers:
            failed_ransac += 1
            continue

        idx_inl = idx_vis[idx_inl_local]
        pts2d_inl = k2d_all[idx_inl]
        pts3d_inl = TANGO_KEYPOINTS[idx_inl]

        # --- SQPNP on inliers ---
        ts0 = time.perf_counter()
        oks, R0, t0v = solve_pnp_sqpnp(pts2d_inl, pts3d_inl, K)
        ts1 = time.perf_counter()
        t_sqpnp.append(ts1 - ts0)
        if not oks:
            failed_sqpnp += 1
            continue

        # Baseline metrics
        E0, e0, q0, s0 = compute_metrics_aligned(R_gt, t_true, R0, t0v)
        r0 = reprojection_rmse(R0, t0v, pts3d_inl, pts2d_inl, K)

        Et_pre.append(E0)
        et_pre.append(e0)
        eq_pre.append(q0)
        slab_pre.append(s0)
        rmse_pre.append(r0)

        # Pseudo-conf from reprojection errors (on inliers)
        err0_kp = per_keypoint_reproj_error(R0, t0v, pts3d_inl, pts2d_inl, K)
        conf_kp = pseudo_conf_from_errors(
            err0_kp, sigma_px=cfg.conf_sigma_px, conf_min=cfg.conf_min)
        vis_inl = vis_all[idx_inl]

        # Final defaults
        R_fin, t_fin = R0, t0v
        refine_info = None
        idx_final = idx_inl

        # --- Weighted LM refine ---
        if not args.no_refine:
            tf0 = time.perf_counter()

            idx_keep_local = np.arange(idx_inl.size)
            if cfg.do_retrim and idx_inl.size >= cfg.min_after_trim:
                keep_frac = 1.0 - max(0.0, min(1.0, cfg.trim_frac))
                keep_idx, _ = retrim_keep_best(
                    R0, t0v, pts3d_inl, pts2d_inl, K,
                    keep_frac=keep_frac, min_keep=cfg.min_after_trim
                )
                idx_keep_local = keep_idx

            pts2d_use = pts2d_inl[idx_keep_local]
            pts3d_use = pts3d_inl[idx_keep_local]
            vis_use = vis_inl[idx_keep_local]
            conf_use = conf_kp[idx_keep_local]
            idx_use_global = idx_inl[idx_keep_local]

            n_after_trim_list.append(int(idx_use_global.size))

            okf, Rf, tfv, info = refine_pose_lm_weighted(
                R0, t0v, K,
                pts3d_use, pts2d_use,
                vis_use, conf_use,
                cfg
            )

            tf1 = time.perf_counter()
            t_ref.append(tf1 - tf0)

            refine_info = info

            if okf:
                refined_ok += 1

                rmse_before = reprojection_rmse(
                    R0, t0v, pts3d_use, pts2d_use, K)
                rmse_after = reprojection_rmse(
                    Rf, tfv, pts3d_use, pts2d_use, K)

                if (rmse_after + cfg.accept_eps_rmse) < rmse_before:
                    refined_accepted += 1
                    R_fin, t_fin = Rf, tfv
                    idx_final = idx_use_global
                else:
                    idx_final = idx_inl

        # Final metrics
        E1, e1, q1, s1 = compute_metrics_aligned(R_gt, t_true, R_fin, t_fin)
        # baseline inliers for comparability
        r1 = reprojection_rmse(R_fin, t_fin, pts3d_inl, pts2d_inl, K)

        Et_fin.append(E1)
        et_fin.append(e1)
        eq_fin.append(q1)
        slab_fin.append(s1)
        rmse_fin.append(r1)

        results.append({
            "filename": base,
            "chosen_gt_convention": chosen_conv,
            "idx_vis": idx_vis.tolist(),
            "idx_inliers": idx_inl.tolist(),
            "idx_final": idx_final.tolist(),
            "baseline": {
                "E_t_m": float(E0),
                "e_t": float(e0) if np.isfinite(e0) else None,
                "e_q_rad": float(q0),
                "SLAB": float(s0) if np.isfinite(s0) else None,
                "RMSE_px_inliers": float(r0),
                "t": np.asarray(t0v, dtype=float).tolist(),
                "q_wxyz": R_to_quat_wxyz(R0.T).tolist(),
                "per_kp_err_px": err0_kp.tolist(),
                "per_kp_conf": conf_kp.tolist(),
                "per_kp_vis": vis_inl.tolist(),
            },
            "refine": refine_info,
            "final": {
                "E_t_m": float(E1),
                "e_t": float(e1) if np.isfinite(e1) else None,
                "e_q_rad": float(q1),
                "SLAB": float(s1) if np.isfinite(s1) else None,
                "RMSE_px_inliers": float(r1),
                "t": np.asarray(t_fin, dtype=float).tolist(),
                "q_wxyz": R_to_quat_wxyz(R_fin.T).tolist(),
            }
        })

    # ------------------------------------------------------------------
    # TOTAL TIMING (seconds)
    # ------------------------------------------------------------------
    total_ransac = total_time_stats(np.array(t_ransac, dtype=float))
    total_sqpnp = total_time_stats(np.array(t_sqpnp, dtype=float))
    total_refine = total_time_stats(np.array(t_ref, dtype=float))

    total_pnp_sec = (
        float(total_ransac["total_sec"])
        + float(total_sqpnp["total_sec"])
        + float(total_refine["total_sec"])
    )

    eval_wall_t1 = time.perf_counter()
    eval_wall_sec = float(eval_wall_t1 - eval_wall_t0)

    summary = {
        "method": "RANSAC_EPNP__SQPNP__LM_WEIGHTED_ALIGNED",
        "chosen_gt_convention": chosen_conv,
        "auto_detect_medians_rad": medians,

        "attempted": int(attempted),
        "success": int(len(results)),
        "missing_predictions": int(missing_pred),
        "skipped": int(skipped),
        "failed_ransac": int(failed_ransac),
        "failed_sqpnp": int(failed_sqpnp),

        "refine_enabled": (not args.no_refine),
        "refine_success": int(refined_ok),
        "refine_accepted": int(refined_accepted),

        "vis_kpts_stats": stats_dict(n_vis_list),
        "inliers_stats": stats_dict(n_inl_list),
        "after_trim_stats": stats_dict(n_after_trim_list),

        "BASELINE_stats": {
            "E_t_m": stats_dict(Et_pre),
            "e_t": stats_dict(et_pre),
            "e_q_rad": stats_dict(eq_pre),
            "SLAB": stats_dict(slab_pre),
            "RMSE_px_inliers": stats_dict(rmse_pre),
        },
        "FINAL_stats": {
            "E_t_m": stats_dict(Et_fin),
            "e_t": stats_dict(et_fin),
            "e_q_rad": stats_dict(eq_fin),
            "SLAB": stats_dict(slab_fin),
            "RMSE_px_inliers": stats_dict(rmse_fin),
        },
        "timing": {
            # per-sample stats + totals
            "PnP_RANSAC": {**stats_dict(np.array(t_ransac, dtype=float)), **total_ransac},
            "PnP_SQPNP":  {**stats_dict(np.array(t_sqpnp, dtype=float)),  **total_sqpnp},
            "Refine_LM":  {**stats_dict(np.array(t_ref, dtype=float)),    **total_refine},

            # combined totals
            "PnP_total_sec": float(total_pnp_sec),

            # whole-script wall time (includes parsing, GT auto-detect, etc.)
            "evaluation_wall_total_sec": float(eval_wall_sec),
        },
        "cfg": {**cfg.__dict__},
        "detailed_results": results,
    }

    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90)
    print(
        f"FILES: attempted={attempted}  success={len(results)}  missing_pred={missing_pred}  skipped={skipped}")
    print(f"PnP fails: ransac={failed_ransac}  sqpnp={failed_sqpnp}")
    print(
        f"REFINE: enabled={not args.no_refine}  success={refined_ok}/{len(results)}  accepted={refined_accepted}/{len(results)}")
    print(f"GT convention chosen: {chosen_conv}")
    print("=" * 90)

    print("\nKEYPOINT COUNTS")
    print(fmt_stats_line("#vis(v>0)", n_vis_list, ""))
    print(fmt_stats_line("#inliers(RANSAC)", n_inl_list, ""))
    if not args.no_refine and len(n_after_trim_list) > 0:
        print(fmt_stats_line("#after_trim", n_after_trim_list, ""))

    print("\nERRORS (BASELINE = RANSAC -> SQPNP on inliers)")
    print(fmt_stats_line("E_t",   Et_pre,   "m"))
    print(fmt_stats_line("e_t",   et_pre,   "-"))
    print(fmt_stats_line("e_q",   eq_pre,   "rad"))
    print(fmt_stats_line("SLAB",  slab_pre, "-"))
    print(fmt_stats_line("RMSE",  rmse_pre, "px"))

    print("\nERRORS (FINAL = refined if accepted else baseline)")
    print(fmt_stats_line("E_t",   Et_fin,   "m"))
    print(fmt_stats_line("e_t",   et_fin,   "-"))
    print(fmt_stats_line("e_q",   eq_fin,   "rad"))
    print(fmt_stats_line("SLAB",  slab_fin, "-"))
    print(fmt_stats_line("RMSE",  rmse_fin, "px"))

    print("\nTIMING (per-call)")
    print(fmt_timing_line("PnP (RANSAC EPnP)", t_ransac))
    print(fmt_timing_line("PnP (SQPNP on inliers)", t_sqpnp))
    if not args.no_refine:
        print(fmt_timing_line("Refine (weighted LM)", t_ref))

    print("\nTOTAL TIMING (seconds)")
    print(
        f"RANSAC total     : {total_ransac['total_sec']:.3f} s  (N={total_ransac['N']})")
    print(
        f"SQPNP total      : {total_sqpnp['total_sec']:.3f} s  (N={total_sqpnp['N']})")
    if not args.no_refine:
        print(
            f"Refine total     : {total_refine['total_sec']:.3f} s  (N={total_refine['N']})")
    print(f"PnP stage TOTAL  : {total_pnp_sec:.3f} s")

    print(
        f"\nEVAL wall-clock TOTAL (includes parsing + auto-detect): {eval_wall_sec:.3f} s")

    print(f"\nSaved JSON : {out_json}")
    print("=" * 90 + "\n")


# =============================================================================
# Main
# =============================================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", required=True)
    p.add_argument("--ground_truth", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--output", required=True)

    # auto-detect
    p.add_argument("--auto_samples", type=int, default=400,
                   help="Samples used for GT convention auto-detect")

    # toggles
    p.add_argument("--no_refine", action="store_true")
    p.add_argument("--no_retrim", action="store_true")

    # RANSAC params
    p.add_argument("--ransac_reproj_px", type=float, default=12.0)
    p.add_argument("--ransac_iters", type=int, default=1500)
    p.add_argument("--ransac_conf", type=float, default=0.999)
    p.add_argument("--min_inliers", type=int, default=6)

    # pseudo-confidence params
    p.add_argument("--conf_sigma_px", type=float, default=10.0)
    p.add_argument("--conf_min", type=float, default=0.05)

    # refine / weights
    p.add_argument("--refine_min_kpts", type=int, default=6)
    p.add_argument(
        "--refine_loss", choices=["linear", "huber", "soft_l1", "cauchy"], default="huber")
    p.add_argument("--refine_huber_delta", type=float, default=3.0)
    p.add_argument("--refine_max_nfev", type=float, default=30)
    p.add_argument("--w_vis2", type=float, default=1.0)
    p.add_argument("--w_vis1", type=float, default=0.6)

    # retrim params
    p.add_argument("--trim_frac", type=float, default=0.20)
    p.add_argument("--min_after_trim", type=int, default=6)

    # acceptance
    p.add_argument("--accept_eps", type=float, default=1e-4)

    args = p.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
