#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Conf sweep + multi-dataset unified eval:
YOLO inference (in-memory) -> PnP (RANSAC EPnP -> SQPNP -> optional weighted LM refine)
-> SPEED+ metrics + per-stage timing.

Produces plots vs conf for 3 datasets (synthetic/lightbox/sunlamp):
- missing predictions (%) vs conf
- inference time vs conf
- pnp timing vs conf
- total time vs conf
- mean rotation error (deg) vs conf
- mean translation error (m) vs conf
- mean slab error vs conf
- mean RMSE (px) vs conf

Design notes:
- No intermediate .txt predictions are required (faster, cleaner).
- GT quaternion convention auto-detected ONCE per dataset (using first conf) like unified_yolo_eval_pipeline.
"""

from __future__ import annotations
import matplotlib.pyplot as plt

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import matplotlib
matplotlib.use("Agg")


# =============================================================================
# Tango keypoints (TANGO/body frame, meters) — same as your unified eval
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
# Camera + GT parsing (aligned with your unified eval)
# =============================================================================
def load_camera(camera_json: str) -> Tuple[np.ndarray, int, int]:
    cam = json.loads(Path(camera_json).read_text())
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
# Quaternion / rotation helpers (same convention logic as unified eval)
# =============================================================================
def normalize_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float).reshape(-1)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / n


def quat_to_R_from_gt(q_raw, order: str) -> np.ndarray:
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
# PnP configuration (copied/condensed from your unified eval)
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

    sw = weights_from_vis_and_conf(vis, conf, cfg)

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
    return keep_idx


# =============================================================================
# YOLO helpers (in-memory)
# =============================================================================
def _to_numpy(x):
    if x is None:
        return None
    try:
        return x.detach().cpu().numpy()
    except Exception:
        try:
            return x.cpu().numpy()
        except Exception:
            return np.asarray(x)


def select_best_det(result, selection: str = "kpt_mean") -> Optional[int]:
    if result.boxes is None or len(result.boxes) == 0:
        return None

    n = len(result.boxes)

    bbox_conf = None
    try:
        bbox_conf = _to_numpy(result.boxes.conf).reshape(-1)
    except Exception:
        bbox_conf = None

    kpt_conf = None
    if (result.keypoints is not None) and hasattr(result.keypoints, "conf") and (result.keypoints.conf is not None):
        try:
            kpt_conf = np.asarray(
                _to_numpy(result.keypoints.conf), dtype=float)
            if kpt_conf.ndim == 1:
                kpt_conf = kpt_conf.reshape(1, -1)
        except Exception:
            kpt_conf = None

    if kpt_conf is not None and kpt_conf.ndim == 2 and kpt_conf.shape[0] == n and selection.startswith("kpt_"):
        if selection == "kpt_mean":
            scores = np.nanmean(kpt_conf, axis=1)
        elif selection == "kpt_min":
            scores = np.nanmin(kpt_conf, axis=1)
        elif selection == "kpt_p25":
            scores = np.nanpercentile(kpt_conf, 25, axis=1)
        else:
            scores = np.nanmean(kpt_conf, axis=1)
        return int(np.nanargmax(scores))

    if bbox_conf is not None and bbox_conf.size == n:
        return int(np.argmax(bbox_conf))

    return 0


def yolo_predict_keypoints(
    model: YOLO,
    img_bgr: np.ndarray,
    conf_det: float,
    imgsz: int,
    kp_vis_thr: float,
    selection: str,
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Returns:
      ok, k2d_px (K,2), vis (K,) in {0,1,2}
    ok=False if no detection or keypoints missing.
    """
    H, W = img_bgr.shape[:2]
    res = model.predict(source=img_bgr, conf=conf_det,
                        imgsz=imgsz, verbose=False)[0]

    if res.boxes is None or len(res.boxes) == 0:
        return False, None, None
    if res.keypoints is None or res.keypoints.xy is None:
        return False, None, None

    best_idx = select_best_det(res, selection=selection)
    if best_idx is None:
        return False, None, None

    kxy = np.asarray(_to_numpy(res.keypoints.xy)[
                     best_idx], dtype=float)  # (K,2) px

    if hasattr(res.keypoints, "conf") and res.keypoints.conf is not None:
        kc_all = _to_numpy(res.keypoints.conf)
        kc_all = np.asarray(kc_all, dtype=float)
        if kc_all.ndim == 1:
            kconf = kc_all
        else:
            kconf = kc_all[best_idx]
    else:
        kconf = np.ones((kxy.shape[0],), dtype=float)

    vis = np.zeros((kxy.shape[0],), dtype=int)
    for i, c in enumerate(kconf):
        c = float(c)
        if c > kp_vis_thr:
            vis[i] = 2
        elif c > 0.0:
            vis[i] = 1
        else:
            vis[i] = 0

    # Keep coords as pixels directly (aligned with unified eval)
    return True, kxy, vis


# =============================================================================
# GT convention auto-detect (once per dataset)
# =============================================================================
def candidate_errors_for_sample(R_pred, q_raw):
    q_raw = np.asarray(q_raw, dtype=float).reshape(-1)

    R_vbs2tango_A = quat_to_R_from_gt(q_raw, "wxyz")
    R_tango2vbs_A = R_vbs2tango_A.T

    R_vbs2tango_B = quat_to_R_from_gt(q_raw, "xyzw")
    R_tango2vbs_B = R_vbs2tango_B.T

    errs = {
        "wxyz_vbs2tango": rot_angle_from_R(R_pred.T @ R_tango2vbs_A.T),
        "wxyz_tango2vbs": rot_angle_from_R(R_pred.T @ R_vbs2tango_A.T),
        "xyzw_vbs2tango": rot_angle_from_R(R_pred.T @ R_tango2vbs_B.T),
        "xyzw_tango2vbs": rot_angle_from_R(R_pred.T @ R_vbs2tango_B.T),
    }
    return errs


def pick_best_convention(errs_per_candidate: Dict[str, List[float]]):
    med = {}
    for k, vals in errs_per_candidate.items():
        v = np.asarray(vals, dtype=float)
        v = v[np.isfinite(v)]
        med[k] = float(np.median(v)) if v.size else float("inf")
    best = min(med, key=med.get)
    return best, med


def autodetect_gt_convention(
    model: YOLO,
    anns: List[Dict[str, Any]],
    images_dir: Path,
    K: np.ndarray,
    cfg: RefineConfig,
    conf_det: float,
    imgsz: int,
    kp_vis_thr: float,
    selection: str,
    auto_samples: int,
) -> Tuple[str, Dict[str, float]]:
    candidates = ["wxyz_vbs2tango", "wxyz_tango2vbs",
                  "xyzw_vbs2tango", "xyzw_tango2vbs"]
    errs_per_candidate = {k: [] for k in candidates}

    used = 0
    for ann in anns:
        fname = Path(parse_filename(ann)).name
        img_path = images_dir / fname
        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        ok_pred, k2d_all, vis_all = yolo_predict_keypoints(
            model, img, conf_det, imgsz, kp_vis_thr, selection
        )
        if not ok_pred:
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

        q_raw, _t_true = parse_gt_pose_raw(ann)
        cand = candidate_errors_for_sample(R_pred, q_raw)
        for k, v in cand.items():
            errs_per_candidate[k].append(v)

        used += 1
        if used >= auto_samples:
            break

    chosen, medians = pick_best_convention(errs_per_candidate)
    return chosen, medians


# =============================================================================
# Sweep core
# =============================================================================
def list_images(images_dir: Path) -> Dict[str, Path]:
    exts = [".jpg", ".jpeg", ".png", ".bmp"]
    files = []
    for e in exts:
        files += list(images_dir.glob(f"*{e}"))
        files += list(images_dir.glob(f"*{e.upper()}"))
    return {p.name: p for p in sorted(files)}


def mean_or_nan(x: List[float]) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if a.size else float("nan")


def run_one_dataset_one_conf(
    model: YOLO,
    dataset_name: str,
    images_dir: Path,
    gt_json: Path,
    camera_json: Path,
    conf_det: float,
    imgsz: int,
    kp_vis_thr: float,
    selection: str,
    cfg: RefineConfig,
    chosen_gt_conv: str,
    do_refine: bool,
) -> Dict[str, Any]:
    K, W, H = load_camera(str(camera_json))
    anns = json.loads(gt_json.read_text())

    img_map = list_images(images_dir)

    # Counters
    n_total_gt = len(anns)
    missing_img = 0
    missing_pred = 0
    skipped_few_kpts = 0
    failed_ransac = 0
    failed_sqpnp = 0
    success = 0

    # Metrics accumulators (FINAL pose)
    E_t_list, e_t_list, e_q_list, slab_list, rmse_list = [], [], [], [], []

    # Timings totals (seconds)
    t_inf_total = 0.0
    t_ransac_total = 0.0
    t_sqpnp_total = 0.0
    t_ref_total = 0.0

    for ann in anns:
        fname = Path(parse_filename(ann)).name
        img_path = img_map.get(fname, None)
        if img_path is None:
            missing_img += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            missing_img += 1
            continue

        # ---- Inference timing (always measured if image exists) ----
        t0 = time.perf_counter()
        ok_pred, k2d_all, vis_all = yolo_predict_keypoints(
            model, img, conf_det, imgsz, kp_vis_thr, selection
        )
        t1 = time.perf_counter()
        t_inf_total += (t1 - t0)

        if not ok_pred:
            missing_pred += 1
            continue

        idx_vis = choose_vis_indices(vis_all)
        if idx_vis.size < cfg.min_kpts_for_pnp:
            skipped_few_kpts += 1
            continue

        pts2d_vis = k2d_all[idx_vis]
        pts3d_vis = TANGO_KEYPOINTS[idx_vis]

        # ---- RANSAC timing ----
        tr0 = time.perf_counter()
        okr, Rr, trv, inl_mask = solve_pnp_ransac(pts2d_vis, pts3d_vis, K, cfg)
        tr1 = time.perf_counter()
        t_ransac_total += (tr1 - tr0)

        if not okr:
            failed_ransac += 1
            continue

        idx_inl_local = np.where(inl_mask)[0]
        if idx_inl_local.size < cfg.min_inliers:
            failed_ransac += 1
            continue

        pts2d_inl = pts2d_vis[idx_inl_local]
        pts3d_inl = pts3d_vis[idx_inl_local]
        vis_inl = vis_all[idx_vis[idx_inl_local]]

        # ---- SQPNP timing ----
        ts0 = time.perf_counter()
        oks, R0, t0v = solve_pnp_sqpnp(pts2d_inl, pts3d_inl, K)
        ts1 = time.perf_counter()
        t_sqpnp_total += (ts1 - ts0)

        if not oks:
            failed_sqpnp += 1
            continue

        # Build GT (aligned)
        q_raw, t_true = parse_gt_pose_raw(ann)
        R_gt = build_R_gt(q_raw, chosen_gt_conv)

        # Optional refine
        R_fin, t_fin = R0, t0v
        if do_refine:
            # pseudo-conf from reproj errors
            err0_kp = per_keypoint_reproj_error(
                R0, t0v, pts3d_inl, pts2d_inl, K)
            conf_kp = pseudo_conf_from_errors(
                err0_kp, cfg.conf_sigma_px, cfg.conf_min)

            # retrim
            idx_keep_local = np.arange(pts2d_inl.shape[0])
            if cfg.do_retrim and pts2d_inl.shape[0] >= cfg.min_after_trim:
                keep_frac = 1.0 - max(0.0, min(1.0, cfg.trim_frac))
                idx_keep_local = retrim_keep_best(
                    R0, t0v, pts3d_inl, pts2d_inl, K,
                    keep_frac=keep_frac, min_keep=cfg.min_after_trim
                )

            pts2d_use = pts2d_inl[idx_keep_local]
            pts3d_use = pts3d_inl[idx_keep_local]
            vis_use = vis_inl[idx_keep_local]
            conf_use = conf_kp[idx_keep_local]

            tf0 = time.perf_counter()
            okf, Rf, tfv, _info = refine_pose_lm_weighted(
                R0, t0v, K, pts3d_use, pts2d_use, vis_use, conf_use, cfg
            )
            tf1 = time.perf_counter()
            t_ref_total += (tf1 - tf0)

            if okf:
                rmse_before = reprojection_rmse(
                    R0, t0v, pts3d_use, pts2d_use, K)
                rmse_after = reprojection_rmse(
                    Rf, tfv, pts3d_use, pts2d_use, K)
                if (rmse_after + cfg.accept_eps_rmse) < rmse_before:
                    R_fin, t_fin = Rf, tfv

        # Metrics (final) — RMSE computed on inliers for comparability
        E_t, e_t, e_q, slab = compute_metrics_aligned(
            R_gt, t_true, R_fin, t_fin)
        rmse_px = reprojection_rmse(R_fin, t_fin, pts3d_inl, pts2d_inl, K)

        E_t_list.append(E_t)
        e_t_list.append(e_t)
        e_q_list.append(e_q)
        slab_list.append(slab)
        rmse_list.append(rmse_px)
        success += 1

    # Missing predictions rate: include missing image + missing pred as "missing"
    missing_total = missing_img + missing_pred
    missing_pct = 100.0 * \
        (missing_total / n_total_gt) if n_total_gt > 0 else float("nan")

    # Per-image average times (include images in GT; missing image contributes 0 here)
    # (Interpretation: expected processing time per GT sample)
    denom = float(n_total_gt) if n_total_gt > 0 else 1.0
    inf_ms = 1000.0 * (t_inf_total / denom)
    pnp_ms = 1000.0 * ((t_ransac_total + t_sqpnp_total + t_ref_total) / denom)
    total_ms = inf_ms + pnp_ms

    out = {
        "dataset": dataset_name,
        "conf": float(conf_det),

        "total_images_gt": int(n_total_gt),
        "missing_images": int(missing_img),
        "missing_predictions": int(missing_pred),
        "missing_total": int(missing_total),
        "missing_pct": float(missing_pct),

        "skipped_few_kpts": int(skipped_few_kpts),
        "failed_ransac": int(failed_ransac),
        "failed_sqpnp": int(failed_sqpnp),
        "success": int(success),
        "success_pct": float(100.0 * (success / n_total_gt)) if n_total_gt > 0 else float("nan"),

        # Mean metrics (final)
        "mean_E_t_m": mean_or_nan(E_t_list),
        "mean_e_t": mean_or_nan(e_t_list),
        "mean_e_q_rad": mean_or_nan(e_q_list),
        "mean_e_q_deg": float(np.degrees(mean_or_nan(e_q_list))) if np.isfinite(mean_or_nan(e_q_list)) else float("nan"),
        "mean_SLAB": mean_or_nan(slab_list),
        "mean_RMSE_px": mean_or_nan(rmse_list),

        # Timings (mean per GT sample)
        "mean_inference_ms_per_img": float(inf_ms),
        "mean_pnp_ms_per_img": float(pnp_ms),
        "mean_total_ms_per_img": float(total_ms),

        # Totals (seconds)
        "total_inference_sec": float(t_inf_total),
        "total_ransac_sec": float(t_ransac_total),
        "total_sqpnp_sec": float(t_sqpnp_total),
        "total_refine_sec": float(t_ref_total),
        "total_pnp_sec": float(t_ransac_total + t_sqpnp_total + t_ref_total),
    }
    return out


# =============================================================================
# Plotting
# =============================================================================
def plot_vs_conf(rows: List[Dict[str, Any]], out_dir: Path, y_key: str, y_label: str, title: str, fname: str):
    out_dir.mkdir(parents=True, exist_ok=True)

    # group by dataset
    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], []).append(r)

    plt.figure()
    for ds, lst in by_ds.items():
        lst = sorted(lst, key=lambda x: x["conf"])
        x = [d["conf"] for d in lst]
        y = [d.get(y_key, float("nan")) for d in lst]
        plt.plot(x, y, marker="o", label=ds)

    plt.xlabel("conf")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / fname, dpi=200)
    plt.close()


# =============================================================================
# Main
# =============================================================================
def parse_confs(args) -> List[float]:
    if args.confs:
        return [float(x.strip()) for x in args.confs.split(",") if x.strip()]
    # range mode
    confs = []
    c = args.conf_start
    while c <= args.conf_end + 1e-12:
        confs.append(float(round(c, 10)))
        c += args.conf_step
    return confs


def main():
    ap = argparse.ArgumentParser(
        "conf sweep unified YOLO->PnP eval (multi-dataset)")
    ap.add_argument("--model", required=True, help="Path to YOLO best.pt")
    ap.add_argument("--out_root", required=True, help="Output root folder")

    # Dataset spec: JSON file with list of dicts: [{name, images, gt, camera}, ...]
    ap.add_argument("--datasets_json", required=True,
                    help="Path to datasets spec JSON")

    # conf sweep
    ap.add_argument("--confs", default="",
                    help="Comma-separated list, e.g. 0.05,0.1,0.25,0.5")
    ap.add_argument("--conf_start", type=float, default=0.1)
    ap.add_argument("--conf_end", type=float, default=0.9)
    ap.add_argument("--conf_step", type=float, default=0.1)

    # inference params
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--kp_vis_thr", type=float, default=0.5)
    ap.add_argument(
        "--selection", choices=["kpt_mean", "kpt_min", "kpt_p25", "bbox"], default="kpt_mean")

    # pnp/refine params
    ap.add_argument("--no_refine", action="store_true")
    ap.add_argument("--no_retrim", action="store_true")
    ap.add_argument("--auto_samples", type=int, default=300)

    ap.add_argument("--ransac_reproj_px", type=float, default=12.0)
    ap.add_argument("--ransac_iters", type=int, default=1500)
    ap.add_argument("--ransac_conf", type=float, default=0.999)
    ap.add_argument("--min_inliers", type=int, default=6)

    ap.add_argument("--conf_sigma_px", type=float, default=10.0)
    ap.add_argument("--conf_min", type=float, default=0.05)

    ap.add_argument("--refine_min_kpts", type=int, default=6)
    ap.add_argument(
        "--refine_loss", choices=["linear", "huber", "soft_l1", "cauchy"], default="huber")
    ap.add_argument("--refine_huber_delta", type=float, default=3.0)
    ap.add_argument("--refine_max_nfev", type=int, default=30)
    ap.add_argument("--w_vis2", type=float, default=1.0)
    ap.add_argument("--w_vis1", type=float, default=0.6)

    ap.add_argument("--trim_frac", type=float, default=0.20)
    ap.add_argument("--min_after_trim", type=int, default=6)
    ap.add_argument("--accept_eps", type=float, default=1e-4)

    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    datasets = json.loads(Path(args.datasets_json).read_text())
    confs = parse_confs(args)

    print(f"[INFO] Loading model: {args.model}")
    model = YOLO(args.model)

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

    rows: List[Dict[str, Any]] = []

    # Per-dataset GT convention detection (once)
    gt_conv_by_ds: Dict[str, str] = {}
    gt_medians_by_ds: Dict[str, Dict[str, float]] = {}

    for ds in datasets:
        name = ds["name"]
        images_dir = Path(ds["images"])
        gt_json = Path(ds["gt"])
        camera_json = Path(ds["camera"])

        K, W, H = load_camera(str(camera_json))
        anns = json.loads(gt_json.read_text())

        # Choose first conf in sweep as auto-detect driver
        conf0 = confs[0]
        print(
            f"\n[GT AUTO] Dataset={name} using conf={conf0} (auto_samples={args.auto_samples})")
        chosen, med = autodetect_gt_convention(
            model=model,
            anns=anns,
            images_dir=images_dir,
            K=K,
            cfg=cfg,
            conf_det=conf0,
            imgsz=args.imgsz,
            kp_vis_thr=args.kp_vis_thr,
            selection=args.selection,
            auto_samples=args.auto_samples,
        )
        gt_conv_by_ds[name] = chosen
        gt_medians_by_ds[name] = med
        print(f"[GT AUTO] CHOSEN for {name}: {chosen}")
        for k, v in sorted(med.items(), key=lambda kv: kv[1]):
            print(f"  - {k:16s} median={v:.6f} rad")

    # Sweep
    for conf_det in confs:
        print(f"\n{'='*90}\n[SWEEP] conf={conf_det}\n{'='*90}")
        for ds in datasets:
            name = ds["name"]
            images_dir = Path(ds["images"])
            gt_json = Path(ds["gt"])
            camera_json = Path(ds["camera"])

            chosen = gt_conv_by_ds[name]

            print(f"[RUN] dataset={name} conf={conf_det} (GTconv={chosen})")
            r = run_one_dataset_one_conf(
                model=model,
                dataset_name=name,
                images_dir=images_dir,
                gt_json=gt_json,
                camera_json=camera_json,
                conf_det=conf_det,
                imgsz=args.imgsz,
                kp_vis_thr=args.kp_vis_thr,
                selection=args.selection,
                cfg=cfg,
                chosen_gt_conv=chosen,
                do_refine=(not args.no_refine),
            )
            rows.append(r)
            print(f"  -> missing={r['missing_pct']:.2f}%  success={r['success_pct']:.2f}%  "
                  f"eq={r['mean_e_q_deg']:.3f} deg  Et={r['mean_E_t_m']:.4f} m  "
                  f"inf={r['mean_inference_ms_per_img']:.2f} ms/img  pnp={r['mean_pnp_ms_per_img']:.2f} ms/img")

    # Save CSV
    csv_path = out_root / "summary.csv"
    keys = [
        "dataset", "conf",
        "total_images_gt", "missing_images", "missing_predictions", "missing_total", "missing_pct",
        "skipped_few_kpts", "failed_ransac", "failed_sqpnp", "success", "success_pct",
        "mean_e_q_deg", "mean_E_t_m", "mean_SLAB", "mean_RMSE_px",
        "mean_inference_ms_per_img", "mean_pnp_ms_per_img", "mean_total_ms_per_img",
        "total_inference_sec", "total_pnp_sec", "total_ransac_sec", "total_sqpnp_sec", "total_refine_sec",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"\n[OK] Saved CSV: {csv_path}")

    # Save GT auto-detect info
    (out_root / "gt_convention.json").write_text(json.dumps({
        "chosen": gt_conv_by_ds,
        "medians_rad": gt_medians_by_ds
    }, indent=2))

    # Plots
    plots_dir = out_root / "plots"
    plot_vs_conf(rows, plots_dir, "missing_pct", "Missing (%)",
                 "Missing predictions vs conf", "missing_pct_vs_conf.png")
    plot_vs_conf(rows, plots_dir, "mean_inference_ms_per_img",
                 "Inference (ms / GT sample)", "Inference time vs conf", "inference_ms_vs_conf.png")
    plot_vs_conf(rows, plots_dir, "mean_pnp_ms_per_img",
                 "PnP (ms / GT sample)", "PnP time vs conf", "pnp_ms_vs_conf.png")
    plot_vs_conf(rows, plots_dir, "mean_total_ms_per_img",
                 "Total (ms / GT sample)", "Total time vs conf", "total_ms_vs_conf.png")

    plot_vs_conf(rows, plots_dir, "mean_e_q_deg", "Mean rotation error (deg)",
                 "Mean rotation error vs conf", "eq_deg_vs_conf.png")
    plot_vs_conf(rows, plots_dir, "mean_E_t_m", "Mean translation error (m)",
                 "Mean translation error vs conf", "Et_m_vs_conf.png")
    plot_vs_conf(rows, plots_dir, "mean_SLAB", "Mean SLAB",
                 "Mean SLAB vs conf", "slab_vs_conf.png")
    plot_vs_conf(rows, plots_dir, "mean_RMSE_px", "Mean RMSE (px)",
                 "Mean reprojection RMSE vs conf", "rmse_px_vs_conf.png")

    print(f"[OK] Saved plots in: {plots_dir}")


if __name__ == "__main__":
    main()
