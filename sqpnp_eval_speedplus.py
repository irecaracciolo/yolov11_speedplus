"""
SPEED+ evaluation (clean, final):
YOLO keypoints (x y vis) -> SQPNP -> Top-K by reprojection -> SQPNP -> metrics.

What it outputs (successful-only):
- E_t [m], e_t [-], e_q [rad], SLAB [-]
- RMSE_fit (TopK set), RMSE_valid (all valid kpts), RMSE_all11 (all 11 kpts)
- SPEC2021 score_pose (deadbanded)

Key points:
- Auto-detect GT quaternion convention on a subset.
- Consistent rotation comparison:
    solvePnP returns R,t such that: X_cam = R * X_obj + t  (obj=TANGO, cam=VBS)
    => R is "TANGO -> VBS"
  GT chosen convention is converted to R_gt = "TANGO -> VBS"
  Rotation error uses:
    e_q = angle( R_pred.T @ R_gt.T )
  (this matches your fixed results)

Optional:
- Overlay saving for "suspicious" cases:
    e_q > overlay_eq_deg AND RMSE_fit < overlay_rmse_fit_px
  Saves image with YOLO kpts + predicted reproj (all 11) + GT reproj (all 11).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Tuple, List, Optional

import numpy as np
import cv2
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
# SPEC2021 deadbands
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
    return {
        "N": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
    }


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
    return (f"{label}: {s['mean_ms']:.3f} ms/frame "
            f"({s['fps_mean']:.1f} FPS)  "
            f"[median {s['median_ms']:.3f} ms, p90 {s['p90_ms']:.3f} ms, N={s['N']}]")

# ============================================================
# YOLO predictions loader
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
# PnP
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
# Quaternion convention auto-detect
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
        # R_gt = tango2vbs
        "wxyz_vbs2tango": rot_angle_from_R(R_pred.T @ R_tango2vbs_A.T),
        # if q was tango2vbs, invert -> vbs2tango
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
# Overlay helpers (optional)
# ============================================================
def draw_points(img, pts, color, radius=3, thickness=-1):
    h, w = img.shape[:2]
    for (x, y) in pts:
        xi = int(np.clip(x, 0, w - 1))
        yi = int(np.clip(y, 0, h - 1))
        cv2.circle(img, (xi, yi), radius, color, thickness)


def draw_cross(img, pts, color, size=5, thickness=2):
    h, w = img.shape[:2]
    for (x, y) in pts:
        xi = int(np.clip(x, 0, w - 1))
        yi = int(np.clip(y, 0, h - 1))
        cv2.line(img, (xi - size, yi), (xi + size, yi), color, thickness)
        cv2.line(img, (xi, yi - size), (xi, yi + size), color, thickness)


def overlay_debug_image(
    img_path: Path,
    out_path: Path,
    K: np.ndarray,
    k2d_all: np.ndarray,
    mask_valid: np.ndarray,
    R_pred: np.ndarray,
    t_pred: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
):
    img = cv2.imread(str(img_path))
    if img is None:
        return False

    pts_yolo = k2d_all[mask_valid]
    proj_pred = project_points(R_pred, t_pred, TANGO_KEYPOINTS, K)
    proj_gt = project_points(R_gt, t_gt, TANGO_KEYPOINTS, K)

    canvas = img.copy()
    draw_points(canvas, pts_yolo, (255, 255, 0), radius=3,
                thickness=-1)     # cyan: YOLO valid
    draw_cross(canvas, proj_pred, (0, 255, 0), size=5,
               thickness=2)          # green: pred reproj

    # red squares: GT reproj
    for (x, y) in proj_gt:
        xi = int(np.clip(x, 0, canvas.shape[1] - 1))
        yi = int(np.clip(y, 0, canvas.shape[0] - 1))
        cv2.rectangle(canvas, (xi - 4, yi - 4),
                      (xi + 4, yi + 4), (0, 0, 255), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return True


def infer_domain_from_filename(fname: str) -> str:
    s = str(fname).lower()
    if "lightbox" in s or "light_box" in s:
        return "lightbox"
    if "sunlamp" in s or "sun_lamp" in s:
        return "sunlamp"
    return "other"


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

    keep_occluded = not args.only_visible

    # -----------------------------
    # Pass 1: auto-detect convention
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
    # Pass 2: evaluation
    # -----------------------------
    Et_list, et_list, eq_list, slab_list = [], [], [], []
    rmse_fit_list, rmse_valid_list, rmse_all11_list = [], [], []
    score_pose_list = []

    pnp_times_stage1, pnp_times_stage2 = [], []

    total = len(annotations)
    missing_pred = 0
    skipped_few = 0
    failed_pnp = 0
    attempted = 0
    successful = 0

    overlay_saved = 0
    overlay_dir = Path(args.overlay_dir) if args.overlay_dir else None
    images_root = Path(args.images_root) if args.images_root else None

    detailed = []

    for ann in annotations:
        image_id = ann["filename"]
        domain = infer_domain_from_filename(image_id)

        stem = Path(image_id).stem
        lf = pred_dir / f"{stem}.txt"
        if not lf.exists():
            missing_pred += 1
            continue

        q_raw = np.array(ann["q_vbs2tango_true"], dtype=float)
        R_gt = build_R_gt(q_raw, chosen)  # TANGO->VBS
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

        # Stage 1 SQPNP
        t0 = time.perf_counter()
        ok, R0, t0v = solve_pnp_sqpnp(pts2d_valid, pts3d_valid, K)
        t1 = time.perf_counter()
        pnp_times_stage1.append(t1 - t0)
        if not ok:
            failed_pnp += 1
            continue

        # Top-K by reprojection
        Ksel = min(int(args.topk), n_valid)
        if Ksel < int(args.min_k):
            skipped_few += 1
            continue
        sel_idx_local, _e0 = select_best_k_by_reproj(
            R0, t0v, pts3d_valid, pts2d_valid, K, Ksel)
        pts2d_k = pts2d_valid[sel_idx_local]
        pts3d_k = pts3d_valid[sel_idx_local]

        # Stage 2 SQPNP
        t2 = time.perf_counter()
        ok2, R1, t1v = solve_pnp_sqpnp(pts2d_k, pts3d_k, K)
        t3 = time.perf_counter()
        pnp_times_stage2.append(t3 - t2)
        if not ok2:
            failed_pnp += 1
            continue

        # -------------------------
        # Metrics (FINAL, consistent)
        # -------------------------
        E_t = float(np.linalg.norm(
            t_gt - np.asarray(t1v, dtype=float).reshape(3)))
        denom = float(np.linalg.norm(t_gt))
        e_t = float(E_t / denom) if denom > 1e-12 else np.nan

        # Rotation error (fixed)
        e_q = rot_angle_from_R(R1.T @ R_gt.T)

        slab = float(e_t + e_q) if np.isfinite(e_t) else np.nan

        rmse_fit = reprojection_rmse(R1, t1v, pts3d_k, pts2d_k, K)
        rmse_valid = reprojection_rmse(R1, t1v, pts3d_valid, pts2d_valid, K)
        rmse_all11 = reprojection_rmse(R1, t1v, TANGO_KEYPOINTS, k2d_all, K)

        score_pose = spec2021_score_pose(e_t, e_q)

        successful += 1
        Et_list.append(E_t)
        et_list.append(e_t)
        eq_list.append(e_q)
        slab_list.append(slab)
        rmse_fit_list.append(rmse_fit)
        rmse_valid_list.append(rmse_valid)
        rmse_all11_list.append(rmse_all11)
        score_pose_list.append(score_pose)

        # Optional overlay saving
        if (overlay_dir is not None) and (images_root is not None) and (overlay_saved < args.overlay_max):
            if (np.rad2deg(e_q) > args.overlay_eq_deg) and (rmse_fit < args.overlay_rmse_fit_px):
                img_path = images_root / Path(image_id).name
                out_path = overlay_dir / \
                    f"{stem}_eq{int(np.rad2deg(e_q))}_rmse{rmse_fit:.2f}.png"
                if overlay_debug_image(
                    img_path=img_path,
                    out_path=out_path,
                    K=K,
                    k2d_all=k2d_all,
                    mask_valid=mask_valid,
                    R_pred=R1,
                    t_pred=t1v,
                    R_gt=R_gt,
                    t_gt=t_gt,
                ):
                    overlay_saved += 1

        detailed.append({
            "filename": image_id,
            "domain": domain,
            "chosen_gt_convention": chosen,
            "num_valid_kpts": int(n_valid),
            "k_used": int(Ksel),

            "E_t_m": float(E_t),
            "e_t_raw": float(e_t) if np.isfinite(e_t) else None,
            "e_q_rad": float(e_q),
            "SLAB_raw": float(slab) if np.isfinite(slab) else None,

            "RMSE_fit_px": float(rmse_fit) if np.isfinite(rmse_fit) else None,
            "RMSE_valid_px": float(rmse_valid) if np.isfinite(rmse_valid) else None,
            "RMSE_all11_px": float(rmse_all11) if np.isfinite(rmse_all11) else None,

            "score_pose_spec2021": float(score_pose) if np.isfinite(score_pose) else None,

            "t_pred": np.asarray(t1v, dtype=float).reshape(3).tolist(),
            # Save quaternion matching the rotation used in e_q (R1.T)
            "q_pred_wxyz": R_to_quat_wxyz(R1.T).tolist(),
        })

    # -----------------------------
    # Summary print
    # -----------------------------
    def fin(a):
        a = np.asarray(a, float)
        return a[np.isfinite(a)]

    failure_rate = float(failed_pnp) / \
        float(attempted) if attempted > 0 else 0.0
    coverage_success = float(successful) / float(total) if total > 0 else 0.0

    Et_f = fin(Et_list)
    et_f = fin(et_list)
    eq_f = fin(eq_list)
    sl_f = fin(slab_list)
    rm_fit_f = fin(rmse_fit_list)
    rm_val_f = fin(rmse_valid_list)
    rm_all_f = fin(rmse_all11_list)

    print("=" * 90)
    print("FINAL SUMMARY (SQPNP + TopK) — CLEAN")
    print("=" * 90)
    print(f"total_images:              {total}")
    print(f"missing_predictions:       {missing_pred}")
    print(f"skipped_few_keypoints:     {skipped_few}")
    print(f"pnp_attempted:             {attempted}")
    print(f"pnp_failed:                {failed_pnp}")
    print(f"successful:                {successful}")
    print(f"coverage_success (succ/total): {coverage_success:.4f}")
    print(f"failure_rate (fail/attempted): {failure_rate:.4f}")
    print(f"chosen_gt_convention:      {chosen}")
    if overlay_dir is not None:
        print(
            f"overlay_saved:             {overlay_saved}  (dir={overlay_dir})")
    print("-" * 90)
    print(format_timing_line("PnP timing stage-1 (SQPNP)", pnp_times_stage1))
    print(format_timing_line("PnP timing stage-2 (SQPNP)", pnp_times_stage2))
    print("=" * 90)

    if successful > 0:
        print("\nRAW METRICS (successful-only):")
        print(
            f"E_t [m]   : mean={Et_f.mean():.6f}  med={np.median(Et_f):.6f}  p90={np.percentile(Et_f, 90):.6f}  (N={Et_f.size})")
        print(
            f"e_t [-]   : mean={et_f.mean():.6f}  med={np.median(et_f):.6f}  p90={np.percentile(et_f, 90):.6f}  (N={et_f.size})")
        print(
            f"e_q [rad] : mean={eq_f.mean():.6f}  med={np.median(eq_f):.6f}  p90={np.percentile(eq_f, 90):.6f}  (N={eq_f.size})")
        print(
            f"SLAB [-]  : mean={sl_f.mean():.6f}  med={np.median(sl_f):.6f}  p90={np.percentile(sl_f, 90):.6f}  (N={sl_f.size})")

        print("\nRMSE (px):")
        print(
            f"RMSE_fit   : mean={rm_fit_f.mean():.3f}  med={np.median(rm_fit_f):.3f}  p90={np.percentile(rm_fit_f, 90):.3f}")
        print(
            f"RMSE_valid : mean={rm_val_f.mean():.3f}  med={np.median(rm_val_f):.3f}  p90={np.percentile(rm_val_f, 90):.3f}")
        print(
            f"RMSE_all11 : mean={rm_all_f.mean():.3f}  med={np.median(rm_all_f):.3f}  p90={np.percentile(rm_all_f, 90):.3f}")

        # Quick rotation distribution (kept because it's compact and useful)
        deg = np.rad2deg(eq_f)
        print("\nROTATION DISTRIBUTION QUICK CHECK:")
        print(f"Samples analysed: {int(eq_f.size)}")
        print(f"e_q < 10° : {100.0*float(np.mean(deg < 10.0)):.2f}%")
        print(f"e_q < 20° : {100.0*float(np.mean(deg < 20.0)):.2f}%")
        print(f"e_q > 90° : {100.0*float(np.mean(deg > 90.0)):.2f}%")

    # -----------------------------
    # Save JSON
    # -----------------------------
    summary = {
        "method": "SQPNP_TopK_CLEAN",
        "chosen_gt_convention": chosen,
        "auto_detect_medians_rad": medians,
        "params": {
            "topk": int(args.topk),
            "min_k": int(args.min_k),
            "only_visible": bool(args.only_visible),
            "auto_samples": int(args.auto_samples),
            "overlay": {
                "enabled": (args.images_root is not None and args.overlay_dir is not None),
                "images_root": args.images_root,
                "overlay_dir": args.overlay_dir,
                "overlay_max": int(args.overlay_max),
                "overlay_eq_deg": float(args.overlay_eq_deg),
                "overlay_rmse_fit_px": float(args.overlay_rmse_fit_px),
            }
        },
        "counts": {
            "total_images": int(total),
            "missing_predictions": int(missing_pred),
            "skipped_few_keypoints": int(skipped_few),
            "pnp_attempted": int(attempted),
            "pnp_failed": int(failed_pnp),
            "successful": int(successful),
            "coverage_success": float(coverage_success),
            "failure_rate": float(failure_rate),
        },
        "E_t_m": basic_stats(Et_list),
        "e_t": basic_stats(et_list),
        "e_q_rad": basic_stats(eq_list),
        "SLAB_raw": basic_stats(slab_list),

        "RMSE_fit_px": basic_stats(rmse_fit_list),
        "RMSE_valid_px": basic_stats(rmse_valid_list),
        "RMSE_all11_px": basic_stats(rmse_all11_list),

        "timing_stage1_pnp_sec": basic_stats(pnp_times_stage1),
        "timing_stage2_pnp_sec": basic_stats(pnp_times_stage2),
        "timing_stage1_readable": timing_stats_seconds_to_ms_and_fps(pnp_times_stage1),
        "timing_stage2_readable": timing_stats_seconds_to_ms_and_fps(pnp_times_stage2),

        "SPEC2021": {
            "position_eps": float(SPEC2021_POS_EPS),
            "orientation_eps_deg": 0.169,
            "score_pose": basic_stats(score_pose_list),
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
                   help="Use only vis==2 points")
    p.add_argument("--topk", type=int, default=8,
                   help="K to keep after reprojection trimming (typical 6-8)")
    p.add_argument("--min_k", type=int, default=6,
                   help="Minimum kpts required (typical 6)")
    p.add_argument("--auto_samples", type=int, default=400,
                   help="Samples used for GT convention auto-detect")

    # overlays (optional)
    p.add_argument("--images_root", type=str, default=None,
                   help="Folder containing the images (for overlays).")
    p.add_argument("--overlay_dir", type=str, default=None,
                   help="Folder where overlays are saved.")
    p.add_argument("--overlay_max", type=int, default=30,
                   help="Max overlays to save.")
    p.add_argument("--overlay_eq_deg", type=float, default=120.0,
                   help="Overlay trigger: e_q > this [deg].")
    p.add_argument("--overlay_rmse_fit_px", type=float, default=6.0,
                   help="Overlay trigger: RMSE_fit < this [px].")

    args = p.parse_args()
    if args.topk < 4:
        raise ValueError("--topk must be >= 4")
    if args.min_k < 4:
        raise ValueError("--min_k must be >= 4")

    evaluate(args)


if __name__ == "__main__":
    main()
