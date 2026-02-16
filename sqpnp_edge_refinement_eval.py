#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SPEED+ evaluation (ALIGNED + optional edge refine):

Pipeline (aligned to sqpnp_eval_speedplus.py):
  YOLO keypoints (x y vis) -> SQPNP -> Top-K by reprojection -> SQPNP -> metrics

Optional extra stage:
  -> (optional) TRUE edge/chamfer refinement starting from TopK pose
  -> FINAL metrics (refined if success else TopK)

Key alignment points:
- Same YOLO parsing (multi-line: pick highest bbox conf if present)
- Same GT quaternion convention auto-detect (order + direction)
- Same rotation error definition:
    solvePnP returns R_pred = TANGO -> VBS
    R_gt is built as TANGO -> VBS
    e_q = angle( R_pred.T @ R_gt.T )

Outputs:
- PRE (TopK) metrics: should match sqpnp_eval_speedplus.py
- FINAL metrics: refined if enabled and success else PRE
- Timing for stage1, stage2, edge-refine
- JSON with per-sample results
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import matplotlib
matplotlib.use("Agg")


# ============================================================
# SPEED+ TANGO GEOMETRY (11 keypoints)
# ============================================================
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


# ============================================================
# SPEC2021 deadbands (optional score, same as clean script)
# ============================================================
SPEC2021_POS_EPS = 0.002173
SPEC2021_ORI_EPS_RAD = np.deg2rad(0.169)


def spec2021_score_position(err_pos_norm: float) -> float:
    if not np.isfinite(err_pos_norm):
        return np.nan
    return 0.0 if err_pos_norm < SPEC2021_POS_EPS else float(err_pos_norm)


def spec2021_score_orientation(err_ori_rad: float) -> float:
    if not np.isfinite(err_ori_rad):
        return np.nan
    return 0.0 if err_ori_rad < SPEC2021_ORI_EPS_RAD else float(err_ori_rad)


def spec2021_score_pose(err_pos_norm: float, err_ori_rad: float) -> float:
    sp = spec2021_score_position(err_pos_norm)
    so = spec2021_score_orientation(err_ori_rad)
    if not (np.isfinite(sp) and np.isfinite(so)):
        return np.nan
    return float(sp + so)


# ============================================================
# Utilities
# ============================================================
def load_camera(camera_json: str) -> Tuple[np.ndarray, int, int]:
    with open(camera_json, "r") as f:
        cam = json.load(f)
    K = np.array(cam["cameraMatrix"], dtype=float)
    W = int(cam["Nu"])
    H = int(cam["Nv"])
    return K, W, H


def normalize_quat(q):
    q = np.asarray(q, dtype=float).reshape(-1)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / n


def quat_to_R_from_gt(q_raw, order: str) -> np.ndarray:
    """
    Convert quaternion to rotation matrix.
    - order == "wxyz": q_raw = [w,x,y,z]
    - order == "xyzw": q_raw = [x,y,z,w]
    Returns rotation matrix for that quaternion (as given).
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


def R_to_quat_wxyz(Rm: np.ndarray) -> np.ndarray:
    rot = Rotation.from_matrix(np.asarray(Rm, dtype=float))
    q_xyzw = rot.as_quat()  # [x, y, z, w]
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)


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


def reprojection_rmse(R: np.ndarray, t: np.ndarray, pts3d: np.ndarray, pts2d: np.ndarray, K: np.ndarray) -> float:
    proj = project_points(R, t, pts3d, K)
    err = proj - np.asarray(pts2d, dtype=float)
    e = np.sqrt(np.sum(err**2, axis=1))
    return float(np.sqrt(np.mean(e**2))) if e.size else np.nan


def basic_stats(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"N": 0}
    return {"N": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)), "p90": float(np.percentile(a, 90))}


def timing_stats_seconds_to_ms_and_fps(times_sec):
    t = np.asarray(times_sec, dtype=float)
    t = t[np.isfinite(t)]
    if t.size == 0:
        return {"N": 0}
    mean_s = float(t.mean())
    med_s = float(np.median(t))
    p90_s = float(np.percentile(t, 90))
    return {
        "N": int(t.size),
        "mean_ms": mean_s * 1e3,
        "median_ms": med_s * 1e3,
        "p90_ms": p90_s * 1e3,
        "fps_mean": (1.0 / mean_s) if mean_s > 0 else np.nan,
        "fps_median": (1.0 / med_s) if med_s > 0 else np.nan,
    }


def format_timing_line(label: str, times_sec):
    s = timing_stats_seconds_to_ms_and_fps(times_sec)
    if s.get("N", 0) == 0:
        return f"{label}: N=0"
    return (f"{label}: {s['mean_ms']:.3f} ms/frame ({s['fps_mean']:.1f} FPS)  "
            f"[median {s['median_ms']:.3f} ms, p90 {s['p90_ms']:.3f} ms, N={s['N']}]")

# ============================================================
# YOLO predictions loader (ALIGNED)
# ============================================================


def load_yolo_predictions(label_file: Path, W: int, H: int, n_kpts: int = 11):
    """
    Supports:
      A) cls x y w h (x y v)*n
      B) cls x y w h conf (x y v)*n
    If multi-line, pick the highest bbox conf if present, else first.

    Keypoints x,y are normalized [0,1] wrt ORIGINAL image W,H.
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

        if L == 1 + 4 + 1 + expect_kp:  # has bbox conf
            bbox_conf = float(parts[5])
            kp_start = 6
        elif L == 1 + 4 + expect_kp:  # no bbox conf
            bbox_conf = 1.0
            kp_start = 5
        else:
            raise ValueError(f"Unexpected format: len={L} in {label_file}")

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
        v = int(float(kp[3*i + 2]))  # 0/1/2

        u = x_norm * W
        vp = y_norm * H

        k2d[i] = [u, vp]
        vis[i] = v

    return k2d, vis


# ============================================================
# PnP (SQPNP) + TopK selection (ALIGNED)
# ============================================================
def solve_pnp_sqpnp(pts2d, pts3d, K):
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

    Rm, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(-1).astype(float)
    return True, Rm.astype(float), t


def select_best_k_by_reproj(R, t, pts3d, pts2d, K, k):
    proj = project_points(R, t, pts3d, K)
    err = proj - np.asarray(pts2d, dtype=float)
    e = np.sqrt(np.sum(err**2, axis=1))
    order = np.argsort(e)
    k = min(int(k), int(order.size))
    return order[:k], e


# ============================================================
# Quaternion convention auto-detect (ALIGNED)
# ============================================================
def candidate_errors_for_sample(R_pred, q_raw):
    q_raw = np.asarray(q_raw, dtype=float).reshape(-1)

    # wxyz
    R_vbs2tango_A = quat_to_R_from_gt(q_raw, "wxyz")
    R_tango2vbs_A = R_vbs2tango_A.T

    # xyzw
    R_vbs2tango_B = quat_to_R_from_gt(q_raw, "xyzw")
    R_tango2vbs_B = R_vbs2tango_B.T

    # Compare using SAME metric we will use later:
    # e_q = angle(R_pred.T @ R_gt.T)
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


def build_R_gt(q_raw, chosen: str) -> np.ndarray:
    """
    chosen examples: "wxyz_vbs2tango", "xyzw_tango2vbs"
    Returns R_gt as TANGO -> VBS (to match solvePnP output).
    """
    order, direction = chosen.split("_", 1)
    R_vbs2tango = quat_to_R_from_gt(q_raw, order)
    if direction == "vbs2tango":
        return R_vbs2tango.T  # need tango->vbs
    elif direction == "tango2vbs":
        return R_vbs2tango    # already tango->vbs
    else:
        raise ValueError(f"Bad chosen convention: {chosen}")


# ============================================================
# TRUE edge/chamfer refinement (reused, but applied AFTER TopK)
# ============================================================
def get_tango_faces() -> List[List[int]]:
    return [
        [0, 1, 2], [0, 2, 3],     # top
        [4, 6, 5], [4, 7, 6],     # bottom
        [1, 2, 6], [1, 6, 5],     # front (+y)
        [0, 7, 4], [0, 3, 7],     # back (-y)
        [0, 1, 5], [0, 5, 4],     # left (-x)
        [2, 3, 7], [2, 7, 6],     # right (+x)
    ]


def get_tango_lines() -> List[Tuple[int, int]]:
    return [(1, 8), (2, 9), (3, 10)]


def triangle_edges_from_faces(faces: List[List[int]]) -> List[Tuple[int, int]]:
    edges = set()
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            if u == v:
                continue
            e = (u, v) if u < v else (v, u)
            edges.add(e)
    return sorted(list(edges))


@dataclass
class EdgeRefineConfig:
    canny1: int = 60
    canny2: int = 160
    dt_ksize: int = 3

    samples_per_edge: int = 40
    max_samples_total: int = 4000

    huber_delta_px: float = 3.0
    max_nfev: int = 40

    lambda_r: float = 0.5
    lambda_t: float = 0.5

    oob_penalty: float = 50.0


def project_points_cv(pts3d: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray) -> np.ndarray:
    proj, _ = cv2.projectPoints(
        np.asarray(pts3d, np.float32),
        np.asarray(rvec, np.float64).reshape(3, 1),
        np.asarray(tvec, np.float64).reshape(3, 1),
        np.asarray(K, np.float64),
        None
    )
    return proj.reshape(-1, 2)


def bilinear_sample_safe(dt: np.ndarray, xy: np.ndarray, oob_penalty: float = 50.0) -> np.ndarray:
    h, w = dt.shape[:2]
    x = xy[:, 0]
    y = xy[:, 1]

    oob = (x < 0) | (x >= (w - 1)) | (y < 0) | (y >= (h - 1))

    x_cl = np.clip(x, 0, w - 2)
    y_cl = np.clip(y, 0, h - 2)

    x0 = np.floor(x_cl).astype(int)
    y0 = np.floor(y_cl).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1

    Ia = dt[y0, x0]
    Ib = dt[y1, x0]
    Ic = dt[y0, x1]
    Id = dt[y1, x1]

    wa = (x1 - x_cl) * (y1 - y_cl)
    wb = (x1 - x_cl) * (y_cl - y0)
    wc = (x_cl - x0) * (y1 - y_cl)
    wd = (x_cl - x0) * (y_cl - y0)

    d = wa * Ia + wb * Ib + wc * Ic + wd * Id
    d[oob] = oob_penalty
    return d


def build_edge_samples(model_edges: List[Tuple[int, int]], samples_per_edge: int) -> Tuple[np.ndarray, np.ndarray]:
    edge_ids = []
    alphas = []
    for e_id in range(len(model_edges)):
        for s in range(samples_per_edge):
            a = (s + 0.5) / samples_per_edge
            edge_ids.append(e_id)
            alphas.append(a)
    return np.array(edge_ids, dtype=int), np.array(alphas, dtype=float)


def refine_pose_edges(
    img_bgr: np.ndarray,
    K: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    cfg: EdgeRefineConfig,
    debug_out: Optional[str] = None
):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges_img = cv2.Canny(gray, cfg.canny1, cfg.canny2)
    edges_bin = (edges_img > 0).astype(np.uint8)
    inv = 1 - edges_bin
    dt = cv2.distanceTransform(
        inv, distanceType=cv2.DIST_L2, maskSize=cfg.dt_ksize)

    model_edges = triangle_edges_from_faces(
        get_tango_faces()) + list(get_tango_lines())
    edge_ids, alphas = build_edge_samples(model_edges, cfg.samples_per_edge)

    if edge_ids.size > cfg.max_samples_total:
        edge_ids = edge_ids[:cfg.max_samples_total]
        alphas = alphas[:cfg.max_samples_total]

    ij = np.array([model_edges[eid] for eid in edge_ids], dtype=int)
    i_idx = ij[:, 0]
    j_idx = ij[:, 1]
    a = alphas.reshape(-1, 1)

    rvec0, _ = cv2.Rodrigues(np.asarray(R0, dtype=np.float64))
    rvec0 = rvec0.reshape(3).astype(float)
    tvec0 = np.asarray(t0, dtype=float).reshape(3)

    def residuals(p):
        rvec = p[0:3]
        tvec = p[3:6]

        uv = project_points_cv(TANGO_KEYPOINTS, rvec, tvec, K)  # (11,2)
        pts = (1.0 - a) * uv[i_idx] + a * uv[j_idx]            # (M,2)
        d = bilinear_sample_safe(dt, pts, oob_penalty=cfg.oob_penalty)

        reg_r = cfg.lambda_r * (rvec - rvec0)
        reg_t = cfg.lambda_t * (tvec - tvec0)
        return np.concatenate([d, reg_r, reg_t], axis=0)

    p0 = np.concatenate([rvec0, tvec0], axis=0)

    sol = least_squares(
        residuals,
        p0,
        method="trf",
        loss="huber",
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
        "cost": float(sol.cost),
        "nfev": int(sol.nfev),
        "message": str(sol.message),
    }

    if debug_out is not None:
        overlay = img_bgr.copy()
        overlay[edges_bin > 0] = (0, 255, 255)

        def draw_wireframe(R, t, color):
            rv, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
            uv2 = project_points_cv(TANGO_KEYPOINTS, rv.reshape(
                3), np.asarray(t, dtype=float), K)
            for (i, j) in model_edges:
                p0i = tuple(np.round(uv2[i]).astype(int))
                p1i = tuple(np.round(uv2[j]).astype(int))
                cv2.line(overlay, p0i, p1i, color, 2, cv2.LINE_AA)

        draw_wireframe(R0, t0, (255, 0, 0))
        draw_wireframe(R_ref, t_ref, (0, 255, 0))

        Path(debug_out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_out), overlay)

    return bool(sol.success), R_ref.astype(float), t_ref, info


# ============================================================
# Evaluation
# ============================================================
def evaluate(args):
    K, W, H = load_camera(args.camera)
    with open(args.ground_truth, "r") as f:
        annotations = json.load(f)

    pred_dir = Path(args.predictions)
    out_json = Path(args.output)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # refinement images
    images_root = Path(args.images_dir) if args.images_dir else None
    debug_dir = Path(args.debug_dir) if args.debug_dir else None
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    keep_occluded = not args.only_visible

    # -----------------------------
    # Pass 1: auto-detect convention (same as clean)
    # -----------------------------
    candidates = ["wxyz_vbs2tango", "wxyz_tango2vbs",
                  "xyzw_vbs2tango", "xyzw_tango2vbs"]
    errs_per_candidate = {k: [] for k in candidates}

    used = 0
    for ann in annotations:
        stem = Path(ann["filename"]).stem
        lf = pred_dir / f"{stem}.txt"
        if not lf.exists():
            continue
        try:
            k2d, vis = load_yolo_predictions(
                lf, W, H, n_kpts=len(TANGO_KEYPOINTS))
        except Exception:
            continue

        mask = (vis > 0) if keep_occluded else (vis == 2)
        if int(mask.sum()) < max(4, args.min_k):
            continue

        ok, R0, _t0 = solve_pnp_sqpnp(k2d[mask], TANGO_KEYPOINTS[mask], K)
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

    # -----------------------------
    # Pass 2: evaluation (TopK baseline + optional refine)
    # -----------------------------
    Et_pre, et_pre, eq_pre, slab_pre = [], [], [], []
    Et_fin, et_fin, eq_fin, slab_fin = [], [], [], []

    rmse_fit_pre, rmse_valid_pre, rmse_all11_pre = [], [], []
    rmse_fit_fin, rmse_valid_fin, rmse_all11_fin = [], [], []

    score_pose_pre, score_pose_fin = [], []

    t_stage1, t_stage2, t_edge = [], [], []

    total = len(annotations)
    missing_pred = 0
    skipped_few = 0
    failed_pnp = 0
    attempted = 0
    successful = 0
    refined_success = 0
    missing_img = 0

    cfg = EdgeRefineConfig(
        canny1=args.canny1,
        canny2=args.canny2,
        samples_per_edge=args.samples_per_edge,
        max_samples_total=args.max_samples_total,
        huber_delta_px=args.huber_delta_px,
        max_nfev=args.edge_max_nfev,
        lambda_r=args.lambda_r,
        lambda_t=args.lambda_t,
        oob_penalty=args.oob_penalty,
    )

    detailed = []

    for ann in annotations:
        image_id = ann["filename"]
        stem = Path(image_id).stem
        lf = pred_dir / f"{stem}.txt"
        if not lf.exists():
            missing_pred += 1
            continue

        q_raw = np.array(ann["q_vbs2tango_true"], dtype=float)
        R_gt = build_R_gt(q_raw, chosen)                 # TANGO->VBS
        t_gt = np.array(ann["r_Vo2To_vbs_true"], dtype=float).reshape(3)

        try:
            k2d_all, vis_all = load_yolo_predictions(
                lf, W, H, n_kpts=len(TANGO_KEYPOINTS))
        except Exception:
            failed_pnp += 1
            continue

        mask_valid = (vis_all > 0) if keep_occluded else (vis_all == 2)
        n_valid = int(mask_valid.sum())
        if n_valid < max(4, args.min_k):
            skipped_few += 1
            continue

        pts2d_valid = k2d_all[mask_valid]
        pts3d_valid = TANGO_KEYPOINTS[mask_valid]

        attempted += 1

        # ---- Stage 1 SQPNP (valid) ----
        t0 = time.perf_counter()
        ok, R0, t0v = solve_pnp_sqpnp(pts2d_valid, pts3d_valid, K)
        t1 = time.perf_counter()
        t_stage1.append(t1 - t0)
        if not ok:
            failed_pnp += 1
            continue

        # ---- Top-K selection ----
        Ksel = min(int(args.topk), n_valid)
        if Ksel < int(args.min_k):
            skipped_few += 1
            continue
        sel_idx_local, _e0 = select_best_k_by_reproj(
            R0, t0v, pts3d_valid, pts2d_valid, K, Ksel)
        pts2d_k = pts2d_valid[sel_idx_local]
        pts3d_k = pts3d_valid[sel_idx_local]

        # ---- Stage 2 SQPNP (TopK) ----
        t2 = time.perf_counter()
        ok2, R1, t1v = solve_pnp_sqpnp(pts2d_k, pts3d_k, K)
        t3 = time.perf_counter()
        t_stage2.append(t3 - t2)
        if not ok2:
            failed_pnp += 1
            continue

        # ---- PRE metrics (must match clean script) ----
        E_t_pre = float(np.linalg.norm(
            t_gt - np.asarray(t1v, dtype=float).reshape(3)))
        denom = float(np.linalg.norm(t_gt))
        e_t_pre = float(E_t_pre / denom) if denom > 1e-12 else np.nan
        e_q_pre = rot_angle_from_R(R1.T @ R_gt.T)  # ALIGNED
        slab_p = float(e_t_pre + e_q_pre) if np.isfinite(e_t_pre) else np.nan

        rm_fit_p = reprojection_rmse(R1, t1v, pts3d_k, pts2d_k, K)
        rm_val_p = reprojection_rmse(R1, t1v, pts3d_valid, pts2d_valid, K)
        rm_all_p = reprojection_rmse(R1, t1v, TANGO_KEYPOINTS, k2d_all, K)

        sc_pose_p = spec2021_score_pose(e_t_pre, e_q_pre)

        # ---- Optional edge refine (starting from TopK pose) ----
        R_fin, t_fin_v = R1, t1v
        edge_info = None

        if not args.no_edge_refine:
            if images_root is None:
                raise ValueError(
                    "Edge refine enabled but --images_dir not provided.")
            img_path = images_root / Path(image_id).name
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                missing_img += 1
            else:
                te0 = time.perf_counter()
                dbg_out = None
                if debug_dir is not None and (stem in args.debug_stems_set):
                    dbg_out = str(debug_dir / f"{stem}_overlay.png")
                okr, Rr, tr, info = refine_pose_edges(
                    img, K, R1, t1v, cfg, debug_out=dbg_out)

            # info può essere None -> rendiamolo sempre un dict
                edge_info = info if isinstance(info, dict) else {}
                edge_info["success"] = bool(okr)

            # Default: NON accetto il refine finché non dimostra di migliorare
                edge_info["accepted"] = False

                if okr:
                    # Calcolo RMSE della posa raffinata (stessa metrica che già usi dopo)
                    rm_val_r = reprojection_rmse(
                        Rr, tr, pts3d_valid, pts2d_valid, K)
                    rm_all_r = reprojection_rmse(
                        Rr, tr, TANGO_KEYPOINTS, k2d_all, K)

            # Log: confronto prima/dopo
                    edge_info["RMSE_valid_px_before"] = float(
                        rm_val_p) if np.isfinite(rm_val_p) else None
                    edge_info["RMSE_valid_px_after"] = float(
                        rm_val_r) if np.isfinite(rm_val_r) else None
                    edge_info["RMSE_all11_px_before"] = float(
                        rm_all_p) if np.isfinite(rm_all_p) else None
                    edge_info["RMSE_all11_px_after"] = float(
                        rm_all_r) if np.isfinite(rm_all_r) else None

                # Regola di accettazione:
                # accetta SOLO se migliora l'RMSE sui keypoint validi (puoi cambiare criterio se vuoi)
                    if np.isfinite(rm_val_r) and np.isfinite(rm_val_p) and (rm_val_r < rm_val_p):
                        edge_info["accepted"] = True
                        refined_success += 1
                        R_fin, t_fin_v = Rr, tr
                    else:
                        # Fallback: tengo Top-K
                        okr = False

        # ---- FINAL metrics ----
        E_t_fin = float(np.linalg.norm(
            t_gt - np.asarray(t_fin_v, dtype=float).reshape(3)))
        denom2 = float(np.linalg.norm(t_gt))
        e_t_fin = float(E_t_fin / denom2) if denom2 > 1e-12 else np.nan
        e_q_fin = rot_angle_from_R(R_fin.T @ R_gt.T)  # ALIGNED
        slab_f = float(e_t_fin + e_q_fin) if np.isfinite(e_t_fin) else np.nan

        rm_fit_f = reprojection_rmse(R_fin, t_fin_v, pts3d_k, pts2d_k, K)
        rm_val_f = reprojection_rmse(
            R_fin, t_fin_v, pts3d_valid, pts2d_valid, K)
        rm_all_f = reprojection_rmse(
            R_fin, t_fin_v, TANGO_KEYPOINTS, k2d_all, K)

        sc_pose_f = spec2021_score_pose(e_t_fin, e_q_fin)

        successful += 1

        # store arrays
        Et_pre.append(E_t_pre)
        et_pre.append(e_t_pre)
        eq_pre.append(e_q_pre)
        slab_pre.append(slab_p)
        Et_fin.append(E_t_fin)
        et_fin.append(e_t_fin)
        eq_fin.append(e_q_fin)
        slab_fin.append(slab_f)

        rmse_fit_pre.append(rm_fit_p)
        rmse_valid_pre.append(rm_val_p)
        rmse_all11_pre.append(rm_all_p)
        rmse_fit_fin.append(rm_fit_f)
        rmse_valid_fin.append(rm_val_f)
        rmse_all11_fin.append(rm_all_f)

        score_pose_pre.append(sc_pose_p)
        score_pose_fin.append(sc_pose_f)

        detailed.append({
            "filename": image_id,
            "chosen_gt_convention": chosen,
            "num_valid_kpts": int(n_valid),
            "k_used": int(Ksel),

            "PRE": {
                "E_t_m": float(E_t_pre),
                "e_t": float(e_t_pre) if np.isfinite(e_t_pre) else None,
                "e_q_rad": float(e_q_pre),
                "SLAB": float(slab_p) if np.isfinite(slab_p) else None,
                "RMSE_fit_px": float(rm_fit_p) if np.isfinite(rm_fit_p) else None,
                "RMSE_valid_px": float(rm_val_p) if np.isfinite(rm_val_p) else None,
                "RMSE_all11_px": float(rm_all_p) if np.isfinite(rm_all_p) else None,
                "score_pose_spec2021": float(sc_pose_p) if np.isfinite(sc_pose_p) else None,
                "t_pred": np.asarray(t1v, dtype=float).reshape(3).tolist(),
                "q_pred_wxyz": R_to_quat_wxyz(R1).tolist(),
            },
            "FINAL": {
                "E_t_m": float(E_t_fin),
                "e_t": float(e_t_fin) if np.isfinite(e_t_fin) else None,
                "e_q_rad": float(e_q_fin),
                "SLAB": float(slab_f) if np.isfinite(slab_f) else None,
                "RMSE_fit_px": float(rm_fit_f) if np.isfinite(rm_fit_f) else None,
                "RMSE_valid_px": float(rm_val_f) if np.isfinite(rm_val_f) else None,
                "RMSE_all11_px": float(rm_all_f) if np.isfinite(rm_all_f) else None,
                "score_pose_spec2021": float(sc_pose_f) if np.isfinite(sc_pose_f) else None,
                "t_pred": np.asarray(t_fin_v, dtype=float).reshape(3).tolist(),
                "q_pred_wxyz": R_to_quat_wxyz(R_fin).tolist(),
            },
            "edge_refine": edge_info,
        })

    # -----------------------------
    # Summary print
    # -----------------------------
    def fin(a):
        a = np.asarray(a, float)
        return a[np.isfinite(a)]

    print("=" * 100)
    print("SUMMARY — ALIGNED TopK + optional edge refine")
    print("=" * 100)
    print(f"total_images:                  {total}")
    print(f"missing_predictions:           {missing_pred}")
    print(f"skipped_few_keypoints:         {skipped_few}")
    print(f"pnp_attempted:                 {attempted}")
    print(f"pnp_failed:                    {failed_pnp}")
    print(f"successful:                    {successful}")
    print(f"chosen_gt_convention:          {chosen}")
    if not args.no_edge_refine:
        print(f"missing_images:                {missing_img}")
        print(f"edge_refine_success:           {refined_success}/{successful}")
        if debug_dir is not None:
            print(
                f"debug_dir:                     {debug_dir}  (stems: {sorted(args.debug_stems_set)})")
    print("-" * 100)
    print(format_timing_line("PnP timing stage-1 (SQPNP valid)", t_stage1))
    print(format_timing_line("PnP timing stage-2 (SQPNP TopK)", t_stage2))
    if not args.no_edge_refine:
        print(format_timing_line("Edge refine (chamfer)", t_edge))
    print("=" * 100)

    if successful > 0:
        # PRE
        Etp = fin(Et_pre)
        etp = fin(et_pre)
        eqp = fin(eq_pre)
        slp = fin(slab_pre)
        print("\nPRE (TopK) METRICS — should match sqpnp_eval_speedplus.py:")
        print(
            f"E_t [m]   : mean={Etp.mean():.6f}  med={np.median(Etp):.6f}  p90={np.percentile(Etp, 90):.6f}  (N={Etp.size})")
        print(
            f"e_t [-]   : mean={etp.mean():.6f}  med={np.median(etp):.6f}  p90={np.percentile(etp, 90):.6f}  (N={etp.size})")
        print(
            f"e_q [rad] : mean={eqp.mean():.6f}  med={np.median(eqp):.6f}  p90={np.percentile(eqp, 90):.6f}  (N={eqp.size})")
        print(
            f"SLAB [-]  : mean={slp.mean():.6f}  med={np.median(slp):.6f}  p90={np.percentile(slp, 90):.6f}  (N={slp.size})")

        # FINAL
        Etf = fin(Et_fin)
        etf = fin(et_fin)
        eqf = fin(eq_fin)
        slf = fin(slab_fin)
        print("\nFINAL METRICS (refined if enabled & success else PRE):")
        print(
            f"E_t [m]   : mean={Etf.mean():.6f}  med={np.median(Etf):.6f}  p90={np.percentile(Etf, 90):.6f}  (N={Etf.size})")
        print(
            f"e_t [-]   : mean={etf.mean():.6f}  med={np.median(etf):.6f}  p90={np.percentile(etf, 90):.6f}  (N={etf.size})")
        print(
            f"e_q [rad] : mean={eqf.mean():.6f}  med={np.median(eqf):.6f}  p90={np.percentile(eqf, 90):.6f}  (N={eqf.size})")
        print(
            f"SLAB [-]  : mean={slf.mean():.6f}  med={np.median(slf):.6f}  p90={np.percentile(slf, 90):.6f}  (N={slf.size})")

    # -----------------------------
    # Save JSON
    # -----------------------------
    summary = {
        "method": "SQPNP_TopK_ALIGNED_plus_EDGE",
        "chosen_gt_convention": chosen,
        "auto_detect_medians_rad": medians,
        "params": {
            "topk": int(args.topk),
            "min_k": int(args.min_k),
            "only_visible": bool(args.only_visible),
            "auto_samples": int(args.auto_samples),
            "edge_refine_enabled": (not args.no_edge_refine),
            "edge_refine": {
                "images_dir": args.images_dir,
                "canny1": int(args.canny1),
                "canny2": int(args.canny2),
                "samples_per_edge": int(args.samples_per_edge),
                "max_samples_total": int(args.max_samples_total),
                "huber_delta_px": float(args.huber_delta_px),
                "edge_max_nfev": int(args.edge_max_nfev),
                "lambda_r": float(args.lambda_r),
                "lambda_t": float(args.lambda_t),
                "oob_penalty": float(args.oob_penalty),
                "debug_dir": args.debug_dir,
                "debug_stems": sorted(list(args.debug_stems_set)),
            },
        },
        "counts": {
            "total_images": int(total),
            "missing_predictions": int(missing_pred),
            "skipped_few_keypoints": int(skipped_few),
            "pnp_attempted": int(attempted),
            "pnp_failed": int(failed_pnp),
            "successful": int(successful),
            "missing_images": int(missing_img),
            "edge_refine_success": int(refined_success),
        },
        "PRE_stats": {
            "E_t_m": basic_stats(Et_pre),
            "e_t": basic_stats(et_pre),
            "e_q_rad": basic_stats(eq_pre),
            "SLAB_raw": basic_stats(slab_pre),
            "RMSE_fit_px": basic_stats(rmse_fit_pre),
            "RMSE_valid_px": basic_stats(rmse_valid_pre),
            "RMSE_all11_px": basic_stats(rmse_all11_pre),
            "SPEC2021_score_pose": basic_stats(score_pose_pre),
        },
        "FINAL_stats": {
            "E_t_m": basic_stats(Et_fin),
            "e_t": basic_stats(et_fin),
            "e_q_rad": basic_stats(eq_fin),
            "SLAB_raw": basic_stats(slab_fin),
            "RMSE_fit_px": basic_stats(rmse_fit_fin),
            "RMSE_valid_px": basic_stats(rmse_valid_fin),
            "RMSE_all11_px": basic_stats(rmse_all11_fin),
            "SPEC2021_score_pose": basic_stats(score_pose_fin),
        },
        "timing": {
            "stage1_pnp_sec": basic_stats(t_stage1),
            "stage2_pnp_sec": basic_stats(t_stage2),
            "edge_refine_sec": basic_stats(t_edge) if (not args.no_edge_refine) else {"N": 0},
            "stage1_readable": timing_stats_seconds_to_ms_and_fps(t_stage1),
            "stage2_readable": timing_stats_seconds_to_ms_and_fps(t_stage2),
            "edge_readable": timing_stats_seconds_to_ms_and_fps(t_edge) if (not args.no_edge_refine) else {"N": 0},
        },
        "detailed_results": detailed,
    }

    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[OK] Saved JSON: {out_json}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", required=True)
    p.add_argument("--ground_truth", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--output", required=True)

    p.add_argument("--only_visible", action="store_true",
                   help="Use only vis==2 points (default uses vis>0)")
    p.add_argument("--topk", type=int, default=8,
                   help="K kept after reprojection trimming")
    p.add_argument("--min_k", type=int, default=6,
                   help="Minimum kpts required")
    p.add_argument("--auto_samples", type=int, default=400,
                   help="Samples used for GT convention auto-detect")

    # Edge refine on/off + images
    p.add_argument("--no_edge_refine", action="store_true",
                   help="Disable edge refinement")
    p.add_argument("--images_dir", type=str, default=None,
                   help="Folder containing images (needed if edge refine enabled)")

    # Edge refine parameters
    p.add_argument("--canny1", type=int, default=60)
    p.add_argument("--canny2", type=int, default=160)
    p.add_argument("--samples_per_edge", type=int, default=40)
    p.add_argument("--max_samples_total", type=int, default=4000)
    p.add_argument("--huber_delta_px", type=float, default=3.0)
    p.add_argument("--edge_max_nfev", type=int, default=40)
    p.add_argument("--lambda_r", type=float, default=0.5)
    p.add_argument("--lambda_t", type=float, default=0.5)
    p.add_argument("--oob_penalty", type=float, default=50.0)

    # Debug overlays
    p.add_argument("--debug_dir", default=None,
                   help="If set, saves overlay images for selected stems")
    p.add_argument("--debug_stems", default="img000014,img000021",
                   help="Comma-separated stems for overlays")

    args = p.parse_args()
    stems = [s.strip() for s in args.debug_stems.split(",") if s.strip()]
    args.debug_stems_set = set(stems)

    if args.topk < 4:
        raise ValueError("--topk must be >= 4")
    if args.min_k < 4:
        raise ValueError("--min_k must be >= 4")

    if (not args.no_edge_refine) and (args.images_dir is None):
        raise ValueError(
            "Edge refine enabled: you must provide --images_dir, or pass --no_edge_refine.")

    evaluate(args)


if __name__ == "__main__":
    main()
