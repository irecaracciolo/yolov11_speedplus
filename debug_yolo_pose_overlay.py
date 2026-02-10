#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Produce qualitative examples (best/worst) with 4 views per image:
  1) GT keypoints only (from YOLO GT txt)
  2) PRED keypoints only (from YOLO predictions txt)
  3) FINAL reprojection only (from unified_eval final pose + 3D keypoints + K)
  4) Overlay: GT + PRED + FINAL

Optionally also saves a single 2x2 mosaic image.

Selection criterion:
  - Uses FINAL e_q (in degrees) from unified_eval JSON if available.
    Otherwise computes a robust rotation error from quaternions vs GT.

Robust pose convention for overlay:
  - GT quaternion is known: q_vbs2tango_true  => VBS -> TANGO  (so R_tango2vbs = R(q)^T)
  - FINAL quaternion meaning may vary depending on how it was saved in your eval.
    We project FINAL in both ways and choose the one with the smaller RMSE
    vs PRED keypoints (or GT if PRED missing).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import cv2
import numpy as np


# ============================================================
# Loaders
# ============================================================

def load_keypoints_3d_txt(path: Path) -> np.ndarray:
    pts = []
    for line in path.read_text().strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split()
        if len(parts) < 3:
            continue
        x, y, z = map(float, parts[:3])
        pts.append([x, y, z])
    if not pts:
        raise ValueError(f"Nessun punto 3D letto da {path}")
    return np.array(pts, dtype=np.float64)


def load_K_from_camera_json(path: Path) -> np.ndarray:
    data = json.loads(path.read_text())

    def as_3x3(mat):
        if mat is None:
            return None
        arr = np.array(mat, dtype=np.float64)
        if arr.shape == (3, 3):
            return arr
        if arr.size == 9:
            return arr.reshape(3, 3)
        return None

    for k in ["camera_matrix", "K", "intrinsic_matrix", "intrinsics", "cameraMatrix", "camera_matrix_K"]:
        if k in data:
            v = data[k]
            if isinstance(v, dict):
                v = v.get("data", None)
            K = as_3x3(v)
            if K is not None:
                return K

    if "camera" in data and isinstance(data["camera"], dict):
        cam = data["camera"]
        for k in ["camera_matrix", "K", "intrinsic_matrix", "intrinsics", "cameraMatrix"]:
            if k in cam:
                v = cam[k]
                if isinstance(v, dict):
                    v = v.get("data", None)
                K = as_3x3(v)
                if K is not None:
                    return K
        if all(kk in cam for kk in ["fx", "fy", "cx", "cy"]):
            fx, fy, cx, cy = float(cam["fx"]), float(
                cam["fy"]), float(cam["cx"]), float(cam["cy"])
            return np.array([[fx, 0.0, cx],
                             [0.0, fy, cy],
                             [0.0, 0.0, 1.0]], dtype=np.float64)

    if all(k in data for k in ["fx", "fy", "cx", "cy"]):
        fx, fy, cx, cy = float(data["fx"]), float(
            data["fy"]), float(data["cx"]), float(data["cy"])
        return np.array([[fx, 0.0, cx],
                         [0.0, fy, cy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    raise ValueError(
        f"Non riesco a leggere K da {path}. "
        "Serve una chiave tipo camera_matrix/K/intrinsic_matrix oppure fx/fy/cx/cy."
    )


def load_gt_pose_json(path: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    test.json -> fn -> (q_wxyz, t_vbs)
    q key: q_vbs2tango_true   (VBS -> TANGO)
    t key: r_Vo2To_vbs_true   (translation in VBS)
    """
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError("GT JSON non e' una lista.")
    out = {}
    for e in data:
        if not isinstance(e, dict):
            continue
        fn = e.get("filename", None)
        q = e.get("q_vbs2tango_true", None)
        t = e.get("r_Vo2To_vbs_true", None)
        if fn is None or q is None or t is None:
            continue
        fn = Path(str(fn)).name
        q = np.array(q, dtype=np.float64).reshape(-1)
        t = np.array(t, dtype=np.float64).reshape(-1)
        if q.size != 4 or t.size != 3:
            continue
        out[fn] = (q, t)
    if not out:
        raise ValueError("Nessuna posa GT valida trovata nel JSON.")
    return out


def load_unified_eval_final(path: Path) -> Dict[str, Dict[str, Optional[float]]]:
    """
    unified_eval_* -> fn -> {"q": (4,), "t": (3,), "e_q_rad": float|None}
    Expects detailed_results[*].final.{q_wxyz,t,e_q_rad}
    """
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or "detailed_results" not in data:
        raise ValueError(
            "Formato unified_eval JSON non riconosciuto: manca detailed_results.")
    dr = data["detailed_results"]
    if not isinstance(dr, list):
        raise ValueError("detailed_results non e' una lista.")

    out = {}
    for e in dr:
        if not isinstance(e, dict):
            continue
        fn = e.get("filename", None)
        if fn is None:
            continue
        fn = Path(str(fn)).name
        final = e.get("final", None)
        if not isinstance(final, dict):
            continue
        q = final.get("q_wxyz", None)
        t = final.get("t", None)
        eq = final.get("e_q_rad", None)
        if q is None or t is None:
            continue
        q = np.array(q, dtype=np.float64).reshape(-1)
        t = np.array(t, dtype=np.float64).reshape(-1)
        if q.size != 4 or t.size != 3:
            continue
        out[fn] = {"q": q, "t": t, "e_q_rad": float(
            eq) if eq is not None else None}
    if not out:
        raise ValueError(
            "Nessuna posa FINAL valida trovata nel unified_eval JSON.")
    return out


def parse_yolo_pose_kpts(label_path: Path, img_w: int, img_h: int) -> Optional[np.ndarray]:
    """
    YOLO pose txt:
      class xc yc w h (x y v)*N normalized
    Returns: (N,3) [u_px, v_px, vflag] float64 or None
    """
    if not label_path.exists():
        return None
    text = label_path.read_text().strip()
    if not text:
        return None
    parts = text.splitlines()[0].strip().split()
    if len(parts) < 5:
        return None
    kps = list(map(float, parts[5:]))
    if len(kps) == 0 or (len(kps) % 3 != 0):
        return None

    n = len(kps) // 3
    kpts = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        u_n = kps[3*i + 0]
        v_n = kps[3*i + 1]
        vf = kps[3*i + 2]
        kpts[i, 0] = u_n * img_w
        kpts[i, 1] = v_n * img_h
        kpts[i, 2] = vf
    return kpts


# ============================================================
# Geometry
# ============================================================

def quat_wxyz_to_R(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    w, x, y, z = q.tolist()
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),         1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),         2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def project_points_pose(
    K: np.ndarray,
    q_wxyz: np.ndarray,
    t_vbs: np.ndarray,
    pts3d_tango: np.ndarray,
    q_is_vbs2tango: bool,
    dist: np.ndarray | None = None,
) -> np.ndarray:
    """
    Project 3D points expressed in TANGO into the image.
    OpenCV solvePnP returns R_tango2vbs, t_vbs.

    If q represents VBS->TANGO, then R_tango2vbs = R(q)^T.
    If q represents TANGO->VBS, then R_tango2vbs = R(q).
    """
    R_q = quat_wxyz_to_R(q_wxyz).astype(np.float64)
    R_tango2vbs = R_q.T if q_is_vbs2tango else R_q

    rvec, _ = cv2.Rodrigues(R_tango2vbs)
    tvec = np.asarray(t_vbs, dtype=np.float64).reshape(3, 1)

    proj, _ = cv2.projectPoints(
        np.asarray(pts3d_tango, dtype=np.float64).reshape(-1, 1, 3),
        rvec,
        tvec,
        np.asarray(K, dtype=np.float64),
        None if dist is None else np.asarray(
            dist, dtype=np.float64).reshape(-1, 1),
    )
    proj = proj.reshape(-1, 2)

    out = np.zeros((pts3d_tango.shape[0], 3), dtype=np.float64)
    out[:, 0:2] = proj

    # basic visibility: z>0 in camera frame
    Xc = (R_tango2vbs @ pts3d_tango.T).T + \
        np.asarray(t_vbs, dtype=np.float64).reshape(1, 3)
    out[:, 2] = np.where(Xc[:, 2] > 1e-6, 2.0, 0.0)
    return out


def rmse_px(a_kpts: np.ndarray, b_kpts: np.ndarray, require_b_valid: bool = True) -> Tuple[Optional[float], int]:
    """
    RMSE between a and b for corresponding keypoints.
    Uses a valid mask from a (v>0) and optionally b (v>0).
    """
    if a_kpts is None or b_kpts is None:
        return None, 0
    if a_kpts.shape[0] != b_kpts.shape[0]:
        return None, 0
    a_valid = a_kpts[:, 2] > 0
    if require_b_valid:
        b_valid = b_kpts[:, 2] > 0
        mask = a_valid & b_valid
    else:
        mask = a_valid
    idx = np.where(mask)[0]
    if idx.size == 0:
        return None, 0
    d = a_kpts[idx, :2] - b_kpts[idx, :2]
    return float(np.sqrt(np.mean(np.sum(d*d, axis=1)))), int(idx.size)


def rotation_error_deg_from_q(q_pred_wxyz: np.ndarray, q_gt_wxyz: np.ndarray) -> float:
    """
    Robust angle: tries both orientations (direct/inverse) and returns the minimum.
    This avoids exploding angles if one quaternion is the inverse convention.
    """
    R_pred = quat_wxyz_to_R(q_pred_wxyz)
    R_gt = quat_wxyz_to_R(q_gt_wxyz)

    def ang(Ra, Rb):
        R_rel = Ra.T @ Rb
        tr = (np.trace(R_rel) - 1.0) * 0.5
        tr = float(np.clip(tr, -1.0, 1.0))
        return float(np.degrees(np.arccos(tr)))

    return min(
        ang(R_pred,   R_gt),
        ang(R_pred.T, R_gt),
        ang(R_pred,   R_gt.T),
        ang(R_pred.T, R_gt.T),
    )


# ============================================================
# Drawing / Mosaic
# ============================================================

def draw_kpts(
    img,
    kpts_px,
    color_bgr,
    radius=5,
    outline=True,
    skip_invisible=True,
    draw_index=False,
    index_offset=(4, -4),
    index_scale=0.5,
    index_thickness=1,
):
    """
    Draw keypoints and optionally their indices.
    """
    if kpts_px is None:
        return img

    h, w = img.shape[:2]
    for idx, (u, v, vf) in enumerate(kpts_px):
        if skip_invisible and vf <= 0:
            continue

        uu = int(np.clip(u, 0, w - 1))
        vv = int(np.clip(v, 0, h - 1))

        cv2.circle(img, (uu, vv), radius, color_bgr, -1)
        if outline:
            cv2.circle(img, (uu, vv), radius, (255, 255, 255), 1)

        if draw_index:
            dx, dy = index_offset
            text = str(idx)

            cv2.putText(
                img, text, (uu + dx, vv + dy),
                cv2.FONT_HERSHEY_SIMPLEX, index_scale,
                (0, 0, 0), index_thickness + 1, lineType=cv2.LINE_AA
            )
            cv2.putText(
                img, text, (uu + dx, vv + dy),
                cv2.FONT_HERSHEY_SIMPLEX, index_scale,
                color_bgr, index_thickness, lineType=cv2.LINE_AA
            )

    return img


def put_header(img, title: str):
    cv2.putText(img, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (255, 255, 255), 2)
    cv2.putText(img, title, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1)
    return img


def put_lines(img, lines: List[str], start_y: int = 58):
    y = start_y
    for line in lines:
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2)
        cv2.putText(img, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
        y += 30
    return img


def make_mosaic_2x2(a, b, c, d):
    """
    a b
    c d
    Assumes same size; if not, resizes all to min(H,W) among them.
    """
    hs = [im.shape[0] for im in [a, b, c, d]]
    ws = [im.shape[1] for im in [a, b, c, d]]
    H = min(hs)
    W = min(ws)
    ims = [cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
           for im in [a, b, c, d]]
    top = np.hstack([ims[0], ims[1]])
    bot = np.hstack([ims[2], ims[3]])
    return np.vstack([top, bot])


def _bbox_from_kpts(kpts: np.ndarray, pad: float, W: int, H: int):
    """
    kpts: (N,3) with (u,v,vflag). Uses vflag>0.
    pad: fraction of bbox size, e.g. 0.35
    Returns (x1,y1,x2,y2) int clamped, or None.
    """
    if kpts is None:
        return None
    k = np.asarray(kpts, dtype=np.float64)
    if k.ndim != 2 or k.shape[1] < 2:
        return None
    vis = (k[:, 2] > 0) if k.shape[1] >= 3 else np.ones(
        (k.shape[0],), dtype=bool)
    uv = k[vis, :2]
    if uv.shape[0] < 2:
        return None

    x1 = float(np.min(uv[:, 0]))
    x2 = float(np.max(uv[:, 0]))
    y1 = float(np.min(uv[:, 1]))
    y2 = float(np.max(uv[:, 1]))

    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)

    x1 -= pad * bw
    x2 += pad * bw
    y1 -= pad * bh
    y2 += pad * bh

    x1i = int(np.clip(np.floor(x1), 0, W - 1))
    y1i = int(np.clip(np.floor(y1), 0, H - 1))
    x2i = int(np.clip(np.ceil(x2),  0, W - 1))
    y2i = int(np.clip(np.ceil(y2),  0, H - 1))

    if x2i <= x1i or y2i <= y1i:
        return None
    return x1i, y1i, x2i, y2i


def zoom_on_target(
    img: np.ndarray,
    gt2d: Optional[np.ndarray],
    pred2d: Optional[np.ndarray],
    final2d: Optional[np.ndarray],
    pad: float = 0.35,
    out_long_side: int = 1200,
):
    """
    Crops around target using best available keypoints (GT > PRED > FINAL),
    then resizes so that the long side becomes out_long_side.
    """
    H, W = img.shape[:2]

    bbox = _bbox_from_kpts(gt2d, pad, W, H)
    if bbox is None:
        bbox = _bbox_from_kpts(pred2d, pad, W, H)
    if bbox is None:
        bbox = _bbox_from_kpts(final2d, pad, W, H)

    if bbox is None:
        return img  # fallback: no zoom

    x1, y1, x2, y2 = bbox
    crop = img[y1:y2, x1:x2].copy()

    ch, cw = crop.shape[:2]
    if max(ch, cw) <= 0:
        return img

    scale = out_long_side / float(max(ch, cw))
    if scale <= 0:
        return crop

    new_w = max(2, int(round(cw * scale)))
    new_h = max(2, int(round(ch * scale)))
    crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return crop

# ============================================================
# Main
# ============================================================


def main():
    ap = argparse.ArgumentParser(
        description="Save best/worst examples with GT/PRED/FINAL + overlay and optional mosaic.")
    ap.add_argument("--images_root", required=True,
                    help="Cartella immagini (jpg/png)")
    ap.add_argument("--gt_pose_json", required=True,
                    help="GT pose JSON (test.json)")
    ap.add_argument("--unified_eval_json", required=True,
                    help="Unified eval JSON (FINAL pose)")
    ap.add_argument("--kpts3d_txt", required=True,
                    help="keypoints_3d.txt (3D keypoints)")
    ap.add_argument("--camera_json", required=True,
                    help="camera.json (intrinsics)")
    ap.add_argument("--gt_labels_root", required=True,
                    help="Cartella GT txt YOLO pose")
    ap.add_argument("--pred_labels_root", required=True,
                    help="Cartella PRED txt YOLO pose")
    ap.add_argument("--output_dir", required=True,
                    help="Output root (best/ worst/)")
    ap.add_argument("--topk", type=int, default=5, help="Numero best e worst")
    ap.add_argument("--save_mosaic", action="store_true",
                    help="Salva anche un mosaic 2x2 per ogni immagine")
    ap.add_argument("--zoom", action="store_true",
                    help="Zoom (crop) around target to make kp indices readable")
    ap.add_argument("--zoom_pad", type=float, default=0.35,
                    help="Zoom padding fraction around kp bbox")
    ap.add_argument("--zoom_size", type=int, default=1200,
                    help="Output long side for zoomed images")

    args = ap.parse_args()

    images_root = Path(args.images_root)
    gt_labels_root = Path(args.gt_labels_root)
    pred_labels_root = Path(args.pred_labels_root)

    out_root = Path(args.output_dir)
    out_best = out_root / "best"
    out_worst = out_root / "worst"
    out_best.mkdir(parents=True, exist_ok=True)
    out_worst.mkdir(parents=True, exist_ok=True)

    kpts3d = load_keypoints_3d_txt(Path(args.kpts3d_txt))
    K = load_K_from_camera_json(Path(args.camera_json))
    gt_pose = load_gt_pose_json(Path(args.gt_pose_json))
    final_pose = load_unified_eval_final(Path(args.unified_eval_json))

    N3 = kpts3d.shape[0]

    # Build candidate list with FINAL e_q in deg (prefer unified_eval e_q_rad)
    candidates = []
    for fn, (q_gt, t_gt) in gt_pose.items():
        if fn not in final_pose:
            continue
        if not (images_root / fn).exists():
            continue

        f = final_pose[fn]
        if f["e_q_rad"] is not None:
            eq_deg = float(np.degrees(f["e_q_rad"]))
        else:
            eq_deg = rotation_error_deg_from_q(f["q"], q_gt)

        candidates.append((fn, eq_deg))

    if not candidates:
        raise SystemExit(
            "[ERROR] Nessun candidato: controlla matching filename tra test.json e unified_eval e images_root.")

    candidates.sort(key=lambda x: x[1])
    best = candidates[: args.topk]
    worst = list(reversed(candidates[-args.topk:]))

    def save_set(fn: str, eq_deg: float, out_dir: Path):
        img_path = images_root / fn
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Cannot read image: {img_path}")
            return

        H, W = img.shape[:2]

        # --- GT 2D keypoints from txt (GREEN)
        gt_txt = gt_labels_root / Path(fn).with_suffix(".txt").name
        gt2d = parse_yolo_pose_kpts(gt_txt, W, H)
        if gt2d is None:
            print(f"[WARN] Missing GT txt for {fn}: {gt_txt}")
            return

        # --- PRED 2D keypoints from txt (CYAN)
        pred_txt = pred_labels_root / Path(fn).with_suffix(".txt").name
        pred2d = parse_yolo_pose_kpts(pred_txt, W, H)
        if pred2d is None:
            print(f"[WARN] Missing PRED txt for {fn}: {pred_txt}")
            pred2d = None

        # Check keypoint count consistency
        if gt2d.shape[0] != N3:
            print(
                f"[WARN] GT kpts count mismatch for {fn}: gt2d={gt2d.shape[0]} vs kpts3d={N3}.")
        if pred2d is not None and pred2d.shape[0] != N3:
            print(
                f"[WARN] PRED kpts count mismatch for {fn}: pred2d={pred2d.shape[0]} vs kpts3d={N3}. Setting pred2d=None.")
            pred2d = None

        # --- FINAL projection from pose (RED)
        if fn not in final_pose:
            print(f"[WARN] Missing FINAL pose for {fn}")
            return
        q_f = final_pose[fn]["q"]
        t_f = final_pose[fn]["t"]

        # FINAL: try both quaternion meanings and select the best overlay
        final_proj_A = project_points_pose(
            K, q_f, t_f, kpts3d, q_is_vbs2tango=True)
        final_proj_B = project_points_pose(
            K, q_f, t_f, kpts3d, q_is_vbs2tango=False)

        ref2d = pred2d if pred2d is not None else gt2d

        eA, _ = rmse_px(ref2d, final_proj_A, require_b_valid=False)
        eB, _ = rmse_px(ref2d, final_proj_B, require_b_valid=False)

        eA = 1e9 if eA is None else eA
        eB = 1e9 if eB is None else eB

        final_proj = final_proj_A if eA <= eB else final_proj_B
        chosen = "vbs2tango" if eA <= eB else "tango2vbs"

        # --- Make 4 views
        lines = [
            f"FINAL e_q = {eq_deg:.2f} deg",
            f"FINAL proj choice = {chosen} (RMSE: {min(eA, eB):.1f}px)",
        ]

        im_gt = img.copy()
        put_header(im_gt, "GROUND-TRUTH (2D labels)")
        put_lines(im_gt, lines)
        draw_kpts(im_gt, gt2d, color_bgr=(0, 255, 0),
                  radius=6, outline=True, draw_index=True)

        im_pred = img.copy()
        put_header(im_pred, "PREDICTION (YOLO)")
        put_lines(im_pred, lines)
        if pred2d is not None:
            draw_kpts(im_pred, pred2d, color_bgr=(255, 255, 0),
                      radius=6, outline=True, draw_index=True)
        else:
            put_lines(im_pred, ["(no pred txt found)"], start_y=118)

        im_final = img.copy()
        put_header(im_final, "FINAL reprojection")
        put_lines(im_final, lines)
        draw_kpts(im_final, final_proj, color_bgr=(0, 0, 255),
                  radius=6, outline=True, draw_index=True)

        im_overlay = img.copy()
        put_header(im_overlay, "OVERLAY: GT + PRED + FINAL")
        put_lines(im_overlay, lines)
        draw_kpts(im_overlay, gt2d, color_bgr=(
            0, 255, 0), radius=6, outline=True)
        if pred2d is not None:
            draw_kpts(im_overlay, pred2d, color_bgr=(
                255, 255, 0), radius=5, outline=True)
        draw_kpts(im_overlay, final_proj, color_bgr=(
            0, 0, 255), radius=5, outline=True)

        if args.zoom:
            im_gt = zoom_on_target(
                im_gt, gt2d, pred2d, final_proj, pad=args.zoom_pad, out_long_side=args.zoom_size)
            im_pred = zoom_on_target(
                im_pred, gt2d, pred2d, final_proj, pad=args.zoom_pad, out_long_side=args.zoom_size)
            im_final = zoom_on_target(
                im_final, gt2d, pred2d, final_proj, pad=args.zoom_pad, out_long_side=args.zoom_size)
            im_overlay = zoom_on_target(
                im_overlay, gt2d, pred2d, final_proj, pad=args.zoom_pad, out_long_side=args.zoom_size)

        stem = Path(fn).stem
        cv2.imwrite(str(out_dir / f"{stem}_gt.jpg"), im_gt)
        cv2.imwrite(str(out_dir / f"{stem}_pred.jpg"), im_pred)
        cv2.imwrite(str(out_dir / f"{stem}_final.jpg"), im_final)
        cv2.imwrite(str(out_dir / f"{stem}_overlay.jpg"), im_overlay)

        if args.save_mosaic:
            mosaic = make_mosaic_2x2(im_gt, im_pred, im_final, im_overlay)
            cv2.imwrite(str(out_dir / f"{stem}_mosaic.jpg"), mosaic)

        print(
            f"[OK] {out_dir.name}/{fn}  FINAL e_q={eq_deg:.2f} deg  (proj={chosen}, rmse={min(eA, eB):.1f}px)")

    print(f"[INFO] Candidates: {len(candidates)}")
    print(f"[INFO] BEST  FINAL e_q: {best[0][1]:.2f} deg")
    print(f"[INFO] WORST FINAL e_q: {worst[0][1]:.2f} deg")

    for fn, eq_deg in best:
        save_set(fn, eq_deg, out_best)

    for fn, eq_deg in worst:
        save_set(fn, eq_deg, out_worst)

    print(f"[DONE] Output in: {out_root}")


if __name__ == "__main__":
    main()
