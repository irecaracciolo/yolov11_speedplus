#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unified pipeline:
  (GPU) YOLOv11 pose inference -> YOLO-like txt predictions
  (CPU) SPEED+ metrics + PnP RANSAC (EPnP) -> SQPNP -> pseudo-conf -> weighted LM refine -> metrics
  + full timing in seconds and FPS (per-stage and total).

Based on:
- yolo_inference.py  :contentReference[oaicite:2]{index=2}
- sqpnp_ransac_conf_lm_eval_speedplus.py :contentReference[oaicite:3]{index=3}
"""

from __future__ import annotations

import os
import json
import time
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import cv2
import numpy as np

# Ultralytics (GPU inference)
from ultralytics import YOLO

# CPU refinement
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


# =============================================================================
# --------------------------- YOLO INFERENCE (GPU) -----------------------------
# =============================================================================

def _parse_schedule_desc(s: str, default_min: int) -> List[int]:
    s = (s or "").strip()
    if not s:
        return [int(default_min)]
    vals = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok:
            vals.append(int(tok))
    vals = sorted(set(vals), reverse=True)
    return vals if vals else [int(default_min)]


def _tier_from_inliers(n_inl: int, sched_desc: List[int]) -> Optional[int]:
    for thr in sched_desc:
        if n_inl >= thr:
            return thr
    return None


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


def _select_best_det(result, selection="kpt_mean"):
    """
    Select best detection index.
    selection:
      - kpt_mean: argmax mean(kpt_conf)
      - kpt_min : argmax min(kpt_conf)
      - kpt_p25 : argmax 25th percentile(kpt_conf)
      - bbox    : argmax bbox conf
    Falls back to bbox if keypoint conf is unavailable.
    """
    if result.boxes is None or len(result.boxes) == 0:
        return None, {}

    n = len(result.boxes)
    info = {"mode": None}

    bbox_conf = None
    try:
        bbox_conf = _to_numpy(result.boxes.conf).reshape(-1)
    except Exception:
        bbox_conf = None

    kpt_conf = None
    if (result.keypoints is not None) and hasattr(result.keypoints, "conf") and (result.keypoints.conf is not None):
        try:
            kpt_conf = _to_numpy(result.keypoints.conf)
            if kpt_conf is not None:
                kpt_conf = np.asarray(kpt_conf, dtype=float)
                if kpt_conf.ndim == 1:
                    kpt_conf = kpt_conf.reshape(1, -1)
        except Exception:
            kpt_conf = None

    if kpt_conf is not None and kpt_conf.ndim == 2 and kpt_conf.shape[0] == n and selection.startswith("kpt_"):
        if selection == "kpt_mean":
            scores = np.nanmean(kpt_conf, axis=1)
            info["mode"] = "kpt_mean"
        elif selection == "kpt_min":
            scores = np.nanmin(kpt_conf, axis=1)
            info["mode"] = "kpt_min"
        elif selection == "kpt_p25":
            scores = np.nanpercentile(kpt_conf, 25, axis=1)
            info["mode"] = "kpt_p25"
        else:
            scores = np.nanmean(kpt_conf, axis=1)
            info["mode"] = "kpt_mean(default)"

        best_idx = int(np.nanargmax(scores))
        info["scores"] = scores.tolist() if isinstance(
            scores, np.ndarray) else scores
        return best_idx, info

    if bbox_conf is not None and bbox_conf.size == n:
        best_idx = int(np.argmax(bbox_conf))
        info["mode"] = "bbox"
        info["scores"] = bbox_conf.tolist()
        return best_idx, info

    return 0, {"mode": "fallback0"}


def list_images(images_dir: Path) -> List[Path]:
    exts = [".jpg", ".jpeg", ".png", ".bmp"]
    files = []
    for e in exts:
        files.extend(images_dir.glob(f"*{e}"))
        files.extend(images_dir.glob(f"*{e.upper()}"))
    return sorted(files)


def _clip_box_xyxy(x1, y1, x2, y2, W, H):
    x1 = float(np.clip(x1, 0, W - 1))
    y1 = float(np.clip(y1, 0, H - 1))
    x2 = float(np.clip(x2, 0, W - 1))
    y2 = float(np.clip(y2, 0, H - 1))
    if x2 <= x1:
        x2 = min(W - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(H - 1, y1 + 1)
    return x1, y1, x2, y2


def _make_zoom_crop(img, x1, y1, x2, y2, scale=1.2, jitter=0.03):
    """
    Crop centrato sulla bbox con scala e jitter.
    Ritorna: crop_img, (ox, oy) offset top-left del crop in coordinate immagine originale.
    Usa padding nero se il crop esce dai bordi.
    """
    H, W = img.shape[:2]
    bw = (x2 - x1)
    bh = (y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    cx += np.random.uniform(-jitter, jitter) * bw
    cy += np.random.uniform(-jitter, jitter) * bh

    bw2 = bw * scale
    bh2 = bh * scale

    nx1 = int(np.floor(cx - bw2 * 0.5))
    ny1 = int(np.floor(cy - bh2 * 0.5))
    nx2 = int(np.ceil(cx + bw2 * 0.5))
    ny2 = int(np.ceil(cy + bh2 * 0.5))

    pad_l = max(0, -nx1)
    pad_t = max(0, -ny1)
    pad_r = max(0, nx2 - W)
    pad_b = max(0, ny2 - H)

    if pad_l or pad_t or pad_r or pad_b:
        imgp = cv2.copyMakeBorder(
            img, pad_t, pad_b, pad_l, pad_r,
            borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        nx1 += pad_l
        nx2 += pad_l
        ny1 += pad_t
        ny2 += pad_t
    else:
        imgp = img

    crop = imgp[ny1:ny2, nx1:nx2].copy()
    ox = nx1 - pad_l
    oy = ny1 - pad_t
    return crop, ox, oy


def _remap_kpts_to_full(kpts_xy_crop, ox, oy):
    k = np.asarray(kpts_xy_crop, dtype=float).copy()
    k[:, 0] += float(ox)
    k[:, 1] += float(oy)
    return k


def _score_detection(result, det_idx, selection="kpt_mean"):
    """
    Ritorna (score_float, mode_str) usando la stessa logica della selezione.
    """
    n = len(result.boxes) if result.boxes is not None else 0
    if n == 0:
        return None, "none"

    # bbox conf
    bbox_conf = None
    try:
        bbox_conf = _to_numpy(result.boxes.conf).reshape(-1)
    except Exception:
        bbox_conf = None

    # keypoint conf
    kpt_conf = None
    if (result.keypoints is not None) and hasattr(result.keypoints, "conf") and (result.keypoints.conf is not None):
        try:
            kpt_conf = _to_numpy(result.keypoints.conf)
            if kpt_conf is not None:
                kpt_conf = np.asarray(kpt_conf, dtype=float)
                if kpt_conf.ndim == 1:
                    kpt_conf = kpt_conf.reshape(1, -1)
        except Exception:
            kpt_conf = None

    if kpt_conf is not None and kpt_conf.ndim == 2 and kpt_conf.shape[0] == n and selection.startswith("kpt_"):
        row = kpt_conf[det_idx]
        if selection == "kpt_mean":
            return float(np.nanmean(row)), "kpt_mean"
        if selection == "kpt_min":
            return float(np.nanmin(row)), "kpt_min"
        if selection == "kpt_p25":
            return float(np.nanpercentile(row, 25)), "kpt_p25"
        return float(np.nanmean(row)), "kpt_mean(default)"

    if bbox_conf is not None and bbox_conf.size == n:
        return float(bbox_conf[det_idx]), "bbox"

    return 0.0, "fallback0"


def yolo_inference_gpu(
    model_path: str,
    images_dir: str,
    output_dir: str,
    conf_threshold: float = 0.25,
    img_size: int = 640,
    kp_vis_thr: float = 0.5,
    count_only_detected: bool = False,
    selection: str = "kpt_mean",
    device: str = "0",
    half: bool = False,
    # bbox zoom TTA
    bbox_tta: bool = False,
    tta_n: int = 5,
    tta_scale_min: float = 1.10,
    tta_scale_max: float = 1.35,
    tta_jitter: float = 0.03,
) -> Dict[str, Any]:
    """
    Run YOLO inference on GPU and save YOLO-like txt predictions.

    Returns a timing + counters dict that includes:
      - total_infer_sec, n_timed, avg_ms, fps, wall_sec
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images_path = Path(images_dir)
    image_files = list_images(images_path)
    if not image_files:
        raise FileNotFoundError(f"No images found in: {images_dir}")

    print(f"[GPU] Loading YOLO model: {model_path}")
    model = YOLO(model_path)

    # warm-up (not timed)
    img0 = cv2.imread(str(image_files[0]))
    if img0 is not None:
        _ = model.predict(source=img0, conf=conf_threshold,
                          imgsz=img_size, device=device, half=half, verbose=False)

    processed = 0
    skipped_read = 0
    skipped_nodet = 0
    skipped_nokpts = 0

    sel_modes = {}
    total_infer_sec = 0.0
    n_timed = 0

    wall_t0 = time.perf_counter()

    print(
        f"[GPU] Found {len(image_files)} images. Saving txt to: {out_dir.resolve()}")
    print(f"[GPU] conf={conf_threshold} imgsz={img_size} device={device} half={half} kp_vis_thr={kp_vis_thr} selection={selection}")
    print("=" * 80)

    for i, img_path in enumerate(image_files):
        img = cv2.imread(str(img_path))
        if img is None:
            skipped_read += 1
            continue

        H, W = img.shape[:2]

        t0 = time.perf_counter()
        results = model.predict(
            source=img,
            conf=conf_threshold,
            imgsz=img_size,
            device=device,
            half=half,
            verbose=False
        )
        t1 = time.perf_counter()

        result = results[0]
        has_det = (result.boxes is not None) and (len(result.boxes) > 0)

        if (not count_only_detected) or has_det:
            total_infer_sec += (t1 - t0)
            n_timed += 1

        if not has_det:
            skipped_nodet += 1
            continue

        if result.keypoints is None or result.keypoints.xy is None:
            skipped_nokpts += 1
            continue

        best_idx, sel_info = _select_best_det(result, selection=selection)
        if best_idx is None:
            skipped_nodet += 1
            continue

        sel_mode = sel_info.get("mode", "unknown")
        sel_modes[sel_mode] = sel_modes.get(sel_mode, 0) + 1

        # bbox
        box = result.boxes[best_idx]
        xyxy = _to_numpy(box.xyxy)[0]
        x1, y1, x2, y2 = map(float, xyxy)
        bbox_w = float(x2 - x1)
        bbox_h = float(y2 - y1)
        bbox_xc = float(x1 + bbox_w / 2.0)
        bbox_yc = float(y1 + bbox_h / 2.0)

        bbox_xc_norm = float(np.clip(bbox_xc / W, 0.0, 1.0))
        bbox_yc_norm = float(np.clip(bbox_yc / H, 0.0, 1.0))
        bbox_w_norm = float(np.clip(bbox_w / W, 0.0, 1.0))
        bbox_h_norm = float(np.clip(bbox_h / H, 0.0, 1.0))

        try:
            class_id = int(_to_numpy(box.cls)[0])
        except Exception:
            class_id = 0

        # keypoints
        kpts_xy = _to_numpy(result.keypoints.xy)[best_idx]  # (K,2) px
        kpts_xy = np.asarray(kpts_xy, dtype=float)

        if hasattr(result.keypoints, "conf") and result.keypoints.conf is not None:
            kconf_all = _to_numpy(result.keypoints.conf)
            if kconf_all is not None:
                kconf_all = np.asarray(kconf_all, dtype=float)
                if kconf_all.ndim == 1:
                    kpts_conf = kconf_all
                else:
                    kpts_conf = kconf_all[best_idx]
            else:
                kpts_conf = np.ones((kpts_xy.shape[0],), dtype=float)
        else:
            kpts_conf = np.ones((kpts_xy.shape[0],), dtype=float)

        # -----------------------------
        # (optional) bbox zoom TTA
        # -----------------------------
        # candidato iniziale = quello full-frame
        best_candidate = {
            "img_H": H, "img_W": W,
            "class_id": class_id,
            "xyxy": np.array([x1, y1, x2, y2], dtype=float),
            "kpts_xy": kpts_xy,
            "kpts_conf": kpts_conf,
            "score": _score_detection(result, best_idx, selection=selection)[0],
        }

        if bbox_tta:
            # usa bbox del best full-frame come riferimento
            ref_x1, ref_y1, ref_x2, ref_y2 = best_candidate["xyxy"].tolist()

            for _ in range(int(tta_n)):
                scale = float(np.random.uniform(tta_scale_min, tta_scale_max))
                crop, ox, oy = _make_zoom_crop(
                    img, ref_x1, ref_y1, ref_x2, ref_y2,
                    scale=scale, jitter=float(tta_jitter)
                )
                if crop is None or crop.size == 0:
                    continue

                # predict su crop
                res_c = model.predict(
                    source=crop,
                    conf=conf_threshold,
                    imgsz=img_size,
                    device=device,
                    half=half,
                    verbose=False
                )[0]

                has_det_c = (res_c.boxes is not None) and (
                    len(res_c.boxes) > 0)
                if not has_det_c or res_c.keypoints is None or res_c.keypoints.xy is None:
                    continue

                best_idx_c, _ = _select_best_det(res_c, selection=selection)
                if best_idx_c is None:
                    continue

                # bbox crop -> full
                box_c = res_c.boxes[best_idx_c]
                xyxy_c = _to_numpy(box_c.xyxy)[0]
                cx1, cy1, cx2, cy2 = map(float, xyxy_c)
                fx1, fy1, fx2, fy2 = (cx1 + ox, cy1 + oy, cx2 + ox, cy2 + oy)
                fx1, fy1, fx2, fy2 = _clip_box_xyxy(fx1, fy1, fx2, fy2, W, H)

                # class_id (se serve)
                try:
                    class_id_c = int(_to_numpy(box_c.cls)[0])
                except Exception:
                    class_id_c = class_id

                # kpts crop -> full
                kpts_xy_c = _to_numpy(res_c.keypoints.xy)[best_idx_c]
                kpts_xy_c = _remap_kpts_to_full(kpts_xy_c, ox, oy)

                if hasattr(res_c.keypoints, "conf") and res_c.keypoints.conf is not None:
                    kconf_all_c = _to_numpy(res_c.keypoints.conf)
                    if kconf_all_c is not None:
                        kconf_all_c = np.asarray(kconf_all_c, dtype=float)
                        if kconf_all_c.ndim == 1:
                            kpts_conf_c = kconf_all_c
                        else:
                            kpts_conf_c = kconf_all_c[best_idx_c]
                    else:
                        kpts_conf_c = np.ones(
                            (kpts_xy_c.shape[0],), dtype=float)
                else:
                    kpts_conf_c = np.ones((kpts_xy_c.shape[0],), dtype=float)

                sc, _mode = _score_detection(
                    res_c, best_idx_c, selection=selection)
                if sc is None:
                    continue

                if sc > best_candidate["score"]:
                    best_candidate = {
                        "img_H": H, "img_W": W,
                        "class_id": class_id_c,
                        "xyxy": np.array([fx1, fy1, fx2, fy2], dtype=float),
                        "kpts_xy": np.asarray(kpts_xy_c, dtype=float),
                        "kpts_conf": np.asarray(kpts_conf_c, dtype=float),
                        "score": float(sc),
                    }

        # Da qui in poi usa best_candidate invece di (x1,y1,x2,y2,kpts_xy,kpts_conf,class_id)
        class_id = best_candidate["class_id"]
        x1, y1, x2, y2 = best_candidate["xyxy"].tolist()
        kpts_xy = best_candidate["kpts_xy"]
        kpts_conf = best_candidate["kpts_conf"]

        line_parts = [class_id, bbox_xc_norm,
                      bbox_yc_norm, bbox_w_norm, bbox_h_norm]
        for (x, y), c in zip(kpts_xy, kpts_conf):
            x_norm = float(np.clip(x / W, 0.0, 1.0))
            y_norm = float(np.clip(y / H, 0.0, 1.0))
            cc = float(c)

            if cc > kp_vis_thr:
                vis = 2
            elif cc > 0.0:
                vis = 1
            else:
                vis = 0
            line_parts.extend([x_norm, y_norm, vis])

        out_file = out_dir / f"{img_path.stem}.txt"
        line_str = " ".join(f"{p:.6f}" if isinstance(
            p, float) else str(p) for p in line_parts)
        out_file.write_text(line_str + "\n")

        processed += 1

        if (i + 1) % 200 == 0:
            print(f"[GPU] Processed {i+1}/{len(image_files)}...")

    wall_t1 = time.perf_counter()
    wall_sec = float(wall_t1 - wall_t0)

    avg_ms = (1000.0 * total_infer_sec / n_timed) if (n_timed >
                                                      0 and total_infer_sec > 0) else None
    fps = (n_timed / total_infer_sec) if (n_timed >
                                          0 and total_infer_sec > 0) else None

    mode = "detected-only" if count_only_detected else "all-frames"

    print("=" * 80)
    print("[GPU] INFERENCE DONE")
    print(f"Images total:     {len(image_files)}")
    print(f"Saved txt:        {processed}")
    print(f"Skipped (read):   {skipped_read}")
    print(f"Skipped (no det): {skipped_nodet}")
    print(f"Skipped (no kpt): {skipped_nokpts}")
    print(f"Timing mode:      {mode}")
    if avg_ms is not None:
        print(f"Avg inference:    {avg_ms:.3f} ms/frame")
        print(f"Inference speed:  {fps:.3f} FPS")
        print(
            f"Infer total (timed frames only): {total_infer_sec:.3f} s  (n_timed={n_timed})")
        print(f"Infer wall-clock total:         {wall_sec:.3f} s")
    if sel_modes:
        print("Selection modes used:")
        for k, v in sorted(sel_modes.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  - {k}: {v}")
    print("=" * 80)

    return {
        "images_total": int(len(image_files)),
        "saved_txt": int(processed),
        "skipped_read": int(skipped_read),
        "skipped_nodet": int(skipped_nodet),
        "skipped_nokpts": int(skipped_nokpts),
        "selection_modes": sel_modes,
        "timing": {
            "mode": mode,
            "n_timed": int(n_timed),
            "infer_total_sec_timed_frames": float(total_infer_sec),
            "infer_avg_ms": float(avg_ms) if avg_ms is not None else None,
            "infer_fps": float(fps) if fps is not None else None,
            "infer_wall_total_sec": float(wall_sec),
        }
    }


# =============================================================================
# ------------------------ METRICS + REFINEMENT (CPU) --------------------------
# =============================================================================

# Tango keypoints (TANGO/body frame, meters)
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


def load_yolo_predictions(label_file: Path, W: int, H: int, n_kpts: int = 11):
    """
    Expected YOLO txt format (single line):
      class xc yc w h (x y v)*N
    x,y normalized [0,1], v in {0,1,2}
    Returns k2d_px (N,2), vis (N,)
    """
    txt = label_file.read_text().strip()
    if not txt:
        raise ValueError("Empty label file")

    parts = txt.splitlines()[0].strip().split()
    need = 1 + 4 + 3 * n_kpts
    if len(parts) != need:
        raise ValueError(
            f"Unexpected label length={len(parts)} expected={need} in {label_file}")

    kp = parts[5:]
    k2d = np.zeros((n_kpts, 2), dtype=float)
    vis = np.zeros((n_kpts,), dtype=int)

    # aligned: use W, H (not W-1/H-1)
    for i in range(n_kpts):
        x_norm = float(kp[3*i + 0])
        y_norm = float(kp[3*i + 1])
        v = int(float(kp[3*i + 2]))

        u = x_norm * W
        vp = y_norm * H

        k2d[i] = [u, vp]
        vis[i] = v

    return k2d, vis


def normalize_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float).reshape(-1)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / n


def quat_to_R_from_gt(q_raw, order: str) -> np.ndarray:
    """
    order:
      - wxyz: [w,x,y,z]
      - xyzw: [x,y,z,w]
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
    Returns R_gt as TANGO -> VBS (matches solvePnP output).
    """
    order, direction = chosen.split("_", 1)
    R_vbs2tango = quat_to_R_from_gt(q_raw, order)
    if direction == "vbs2tango":
        return R_vbs2tango.T
    elif direction == "tango2vbs":
        return R_vbs2tango
    else:
        raise ValueError(chosen)


def speedplus_score_components(t_gt: np.ndarray, t_est: np.ndarray, e_q_rad: float):
    """
    Official-like SPEED+/SPEC score (sum of dead-zones, NO /2):
      err_pos = ||t_gt - t_est|| / ||t_gt||
      err_ori = e_q_rad
      score_pos = 0 if err_pos < thr_pos else err_pos
      score_ori = 0 if err_ori < thr_ori else err_ori
      score = score_pos + score_ori
    """
    t_gt = np.asarray(t_gt, dtype=float).reshape(3)
    t_est = np.asarray(t_est, dtype=float).reshape(3)

    denom = float(np.linalg.norm(t_gt) + 1e-12)
    err_pos = float(np.linalg.norm(t_gt - t_est) / denom)
    err_ori = float(e_q_rad)

    thr_pos = 0.002173
    thr_ori = float(np.deg2rad(0.169))

    score_pos = 0.0 if err_pos < thr_pos else err_pos
    score_ori = 0.0 if err_ori < thr_ori else err_ori
    score = float(score_pos + score_ori)
    return err_pos, err_ori, score_pos, score_ori, score


def compute_metrics_aligned(R_gt_tango2vbs: np.ndarray, t_true_vbs: np.ndarray,
                            R_pred_tango2vbs: np.ndarray, t_pred_vbs: np.ndarray):
    """
    Returns both:
      - raw slab (historical): e_t + e_q
      - official-like SPEED score: sum of dead-zones (NO /2)
    """
    t_true = np.asarray(t_true_vbs, dtype=float).reshape(3)
    t_pred = np.asarray(t_pred_vbs, dtype=float).reshape(3)

    E_t = float(np.linalg.norm(t_true - t_pred))
    denom = float(np.linalg.norm(t_true))
    e_t = float(E_t / denom) if denom > 1e-12 else np.nan

    # rotation error (rad) with your aligned convention
    e_q = rot_angle_from_R(R_pred_tango2vbs.T @ R_gt_tango2vbs.T)

    slab_raw = float(e_t + e_q) if np.isfinite(e_t) else np.nan

    err_pos, err_ori, sc_pos, sc_ori, speed_score = speedplus_score_components(
        t_true, t_pred, e_q
    )

    return E_t, e_t, e_q, slab_raw, err_pos, err_ori, sc_pos, sc_ori, speed_score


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


def pick_best_convention(errs_per_candidate):
    med = {}
    for k, vals in errs_per_candidate.items():
        v = np.asarray(vals, dtype=float)
        v = v[np.isfinite(v)]
        med[k] = float(np.median(v)) if v.size else float("inf")
    best = min(med, key=med.get)
    return best, med


@dataclass
class RefineConfig:
    min_kpts_for_pnp: int = 4
    min_kpts_for_refine: int = 6
    min_inliers_schedule: str = ""   # es: "11,9,8,6,4"
    fallback_on_fail: bool = True    # se True: mai sample senza posa
    fallback_method: str = "EPNP"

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


def solve_pnp_fallback(pts2d: np.ndarray, pts3d: np.ndarray, K: np.ndarray, method: str):
    flag = cv2.SOLVEPNP_EPNP if method == "EPNP" else cv2.SOLVEPNP_ITERATIVE
    try:
        ok, rvec, tvec = cv2.solvePnP(
            np.asarray(pts3d, np.float32),
            np.asarray(pts2d, np.float32),
            np.asarray(K, np.float64),
            None,
            flags=flag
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
            pts3d_f, rvec, tvec, np.asarray(K, dtype=np.float64), None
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


def _finite(a):
    a = np.asarray(a, dtype=float)
    return a[np.isfinite(a)]


def stats_dict(arr):
    a = _finite(arr)
    if a.size == 0:
        return {"N": 0}
    return {"N": int(a.size), "mean": float(np.mean(a)), "median": float(np.median(a)), "p90": float(np.percentile(a, 90))}


def total_time_stats(times_sec):
    t = _finite(times_sec)
    if t.size == 0:
        return {"N": 0, "total_sec": 0.0, "mean_sec": None}
    return {"N": int(t.size), "total_sec": float(np.sum(t)), "mean_sec": float(np.mean(t))}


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


def fmt_stats_line(name: str, arr, unit: str = "") -> str:
    a = _finite(arr)
    if a.size == 0:
        return f"{name}: N=0"
    mean = float(np.mean(a))
    med = float(np.median(a))
    p90 = float(np.percentile(a, 90))
    u = f" {unit}" if unit else ""
    return f"{name}: N={a.size}  mean={mean:.6g}{u}  median={med:.6g}{u}  p90={p90:.6g}{u}"


def evaluate_cpu(
    camera_json: str,
    ground_truth_json: str,
    predictions_dir: str,
    output_json: str,
    auto_samples: int,
    cfg: RefineConfig,
    no_refine: bool,
) -> Dict[str, Any]:
    """
    CPU evaluation+refinement. Writes output_json and returns summary dict.

    Dynamic model:
      - Uses a descending min-inliers schedule (cfg.min_inliers_schedule) to decide whether
        to trust RANSAC inliers and run SQPNP on them.
      - If RANSAC fails or inliers are below the minimum scheduled threshold, and cfg.fallback_on_fail=True,
        falls back to a deterministic solvePnP (ITERATIVE/EPNP) so that each sample (with >= min_kpts_for_pnp)
        still gets a pose and therefore metrics can be computed (challenge-like).
    """
    # -------------------------
    # Schedule + counters
    # -------------------------
    sched = _parse_schedule_desc(cfg.min_inliers_schedule, cfg.min_inliers)
    sched_min = int(min(sched))
    tier_counts = {f"tier_{t}": 0 for t in sched}
    tier_counts["fallback"] = 0
    tier_counts["pose_fail"] = 0

    eval_wall_t0 = time.perf_counter()

    # -------------------------
    # Load data
    # -------------------------
    K, W, H = load_camera(camera_json)
    with open(ground_truth_json, "r") as f:
        annotations = json.load(f)

    pred_dir = Path(predictions_dir)
    out_json_path = Path(output_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # Local helper: dynamic pose estimation (RANSAC -> SQPNP; else fallback)
    # -------------------------
    def _dynamic_pose_from_visible(
        k2d_all: np.ndarray,
        vis_all: np.ndarray,
        idx_vis: np.ndarray,
        t_ransac_list: List[float],
        t_sqpnp_list: List[float],
    ):
        """
        Returns:
          ok_pose: bool
          R0, t0: pose (TANGO->VBS) as from solvePnP family (OpenCV)
          idx_inl: np.ndarray of global keypoint indices used as inliers (can be idx_vis in fallback)
          n_inl: int
          tier: int|None (schedule tier reached, else None)
          status: str ("tier_x", "fallback", "pose_fail")
        Side effects:
          appends timings to t_ransac_list / t_sqpnp_list where applicable.
          updates tier_counts in the parent scope.
        """
        pts2d_vis = k2d_all[idx_vis]
        pts3d_vis = TANGO_KEYPOINTS[idx_vis]

        # ---- RANSAC
        tr0 = time.perf_counter()
        okr, _Rr, _trv, inl_mask = solve_pnp_ransac(
            pts2d_vis, pts3d_vis, K, cfg)
        tr1 = time.perf_counter()
        t_ransac_list.append(tr1 - tr0)

        if okr and (inl_mask is not None):
            idx_inl_local = np.where(np.asarray(inl_mask, dtype=bool))[0]
            n_inl = int(idx_inl_local.size)
            tier = _tier_from_inliers(n_inl, sched)
        else:
            idx_inl_local = None
            n_inl = 0
            tier = None

        # ---- If we have enough inliers for (some) tier, try SQPNP on inliers
        if okr and (tier is not None) and (idx_inl_local is not None):
            tier_key = f"tier_{tier}"
            tier_counts[tier_key] = tier_counts.get(tier_key, 0) + 1

            idx_inl = idx_vis[idx_inl_local]
            pts2d_inl = k2d_all[idx_inl]
            pts3d_inl = TANGO_KEYPOINTS[idx_inl]

            ts0 = time.perf_counter()
            oks, R0, t0v = solve_pnp_sqpnp(pts2d_inl, pts3d_inl, K)
            ts1 = time.perf_counter()
            t_sqpnp_list.append(ts1 - ts0)

            if (not oks) and cfg.fallback_on_fail:
                tier_counts["fallback"] += 1
                okfb, R0, t0v = solve_pnp_fallback(
                    pts2d_inl, pts3d_inl, K, cfg.fallback_method)
                oks = okfb
                return bool(oks), R0, t0v, idx_inl, n_inl, tier, ("fallback" if oks else "pose_fail")

            return bool(oks), R0, t0v, idx_inl, n_inl, tier, (f"tier_{tier}" if oks else "pose_fail")

        # ---- Otherwise: fallback on visible points (challenge-like coverage)
        if cfg.fallback_on_fail:
            tier_counts["fallback"] += 1
            okfb, R0, t0v = solve_pnp_fallback(
                pts2d_vis, pts3d_vis, K, cfg.fallback_method)
            oks = okfb
            idx_inl = idx_vis.copy()
            return bool(oks), R0, t0v, idx_inl, n_inl, tier, ("fallback" if oks else "pose_fail")

        # ---- No fallback allowed => pose fail
        tier_counts["pose_fail"] += 1
        return False, None, None, None, n_inl, tier, "pose_fail"

    # -------------------------
    # Pass 1: auto-detect GT convention
    # -------------------------
    candidates = ["wxyz_vbs2tango", "wxyz_tango2vbs",
                  "xyzw_vbs2tango", "xyzw_tango2vbs"]
    errs_per_candidate = {k: [] for k in candidates}

    used = 0
    # NOTE: we do NOT want to mix Pass1 timings into final timing stats -> local dummies
    _t_ransac_dummy: List[float] = []
    _t_sqpnp_dummy: List[float] = []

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

        ok_pose, R0, _t0v, _idx_inl, _n_inl, _tier, _status = _dynamic_pose_from_visible(
            k2d_all, vis_all, idx_vis, _t_ransac_dummy, _t_sqpnp_dummy
        )
        if not ok_pose:
            continue

        cand = candidate_errors_for_sample(R0, q_raw)
        for k, v in cand.items():
            errs_per_candidate[k].append(v)

        used += 1
        if used >= auto_samples:
            break

    chosen_conv, medians = pick_best_convention(errs_per_candidate)
    print("\n[CPU] AUTO-DETECT quaternion convention:")
    for k, m in sorted(medians.items(), key=lambda kv: kv[1]):
        print(f"  {k:16s}  median={m:.6f} rad")
    print(f"--> CHOSEN: {chosen_conv}\n")

    # -------------------------
    # Pass 2: evaluation
    # -------------------------
    Et_pre, et_pre, eq_pre, slab_pre, rmse_pre = [], [], [], [], []
    Et_fin, et_fin, eq_fin, slab_fin, rmse_fin = [], [], [], [], []

    # If your compute_metrics_aligned returns SPEED score components too, we keep them (optional)
    speed_pre, speed_fin = [], []

    t_ransac, t_sqpnp, t_ref = [], [], []
    n_vis_list, n_inl_list, n_after_trim_list = [], [], []

    missing_pred = 0
    skipped = 0
    attempted = 0
    pose_fail = 0
    refined_ok = 0
    refined_accepted = 0

    detailed_results: List[Dict[str, Any]] = []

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

        attempted += 1
        n_vis_list.append(int(idx_vis.size))

        # ---- Dynamic pose (RANSAC->SQPNP else fallback)
        ok_pose, R0, t0v, idx_inl, n_inl, tier, status = _dynamic_pose_from_visible(
            k2d_all, vis_all, idx_vis, t_ransac, t_sqpnp
        )
        n_inl_list.append(int(n_inl))

        if (not ok_pose) or (R0 is None) or (t0v is None) or (idx_inl is None):
            pose_fail += 1
            detailed_results.append({
                "filename": base,
                "chosen_gt_convention": chosen_conv,
                "status": "pose_fail",
                "n_vis": int(idx_vis.size),
                "n_inliers": int(n_inl),
                "tier": int(tier) if tier is not None else None,
            })
            continue

        pts2d_inl = k2d_all[idx_inl]
        pts3d_inl = TANGO_KEYPOINTS[idx_inl]
        vis_inl = vis_all[idx_inl]

        # ---- Baseline metrics
        # compute_metrics_aligned in your file returns:
        #   (E_t, e_t, e_q, slab_raw, err_pos, err_ori, sc_pos, sc_ori, speed_score)
        m = compute_metrics_aligned(R_gt, t_true, R0, t0v)
        if isinstance(m, tuple) and len(m) == 9:
            E0, e0, q0, s0, _err_pos0, _err_ori0, _sc_pos0, _sc_ori0, sp0 = m
            speed_pre.append(float(sp0))
        else:
            # backwards compatibility (older signature)
            E0, e0, q0, s0 = m
        r0 = reprojection_rmse(R0, t0v, pts3d_inl, pts2d_inl, K)

        Et_pre.append(float(E0))
        et_pre.append(float(e0) if np.isfinite(e0) else np.nan)
        eq_pre.append(float(q0))
        slab_pre.append(float(s0) if np.isfinite(s0) else np.nan)
        rmse_pre.append(float(r0) if np.isfinite(r0) else np.nan)

        # ---- Pseudo-conf (on the points used for pose)
        err0_kp = per_keypoint_reproj_error(R0, t0v, pts3d_inl, pts2d_inl, K)
        conf_kp = pseudo_conf_from_errors(
            err0_kp, sigma_px=cfg.conf_sigma_px, conf_min=cfg.conf_min)

        # ---- Refine defaults
        R_fin, t_fin = R0, t0v
        refine_info = None
        idx_final = idx_inl

        # ---- Refine (optional)
        if not no_refine:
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
                R0, t0v, K, pts3d_use, pts2d_use, vis_use, conf_use, cfg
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

        # ---- Final metrics
        m2 = compute_metrics_aligned(R_gt, t_true, R_fin, t_fin)
        if isinstance(m2, tuple) and len(m2) == 9:
            E1, e1, q1, s1, _err_pos1, _err_ori1, _sc_pos1, _sc_ori1, sp1 = m2
            speed_fin.append(float(sp1))
        else:
            E1, e1, q1, s1 = m2

        # NOTE: keep RMSE evaluated on the same set used for baseline pose (idx_inl),
        # consistent with your current reporting.
        r1 = reprojection_rmse(R_fin, t_fin, pts3d_inl, pts2d_inl, K)

        Et_fin.append(float(E1))
        et_fin.append(float(e1) if np.isfinite(e1) else np.nan)
        eq_fin.append(float(q1))
        slab_fin.append(float(s1) if np.isfinite(s1) else np.nan)
        rmse_fin.append(float(r1) if np.isfinite(r1) else np.nan)

        detailed_results.append({
            "filename": base,
            "chosen_gt_convention": chosen_conv,
            "status": str(status),
            "tier": int(tier) if tier is not None else None,
            "n_vis": int(idx_vis.size),
            "n_inliers": int(n_inl),
            "idx_vis": idx_vis.tolist(),
            "idx_inliers": idx_inl.tolist(),
            "idx_final": idx_final.tolist(),
            "baseline": {
                "E_t_m": float(E0),
                "e_t": float(e0) if np.isfinite(e0) else None,
                "e_q_rad": float(q0),
                "SLAB": float(s0) if np.isfinite(s0) else None,
                "RMSE_px_inliers": float(r0) if np.isfinite(r0) else None,
                "t": np.asarray(t0v, dtype=float).tolist(),
                "q_wxyz": R_to_quat_wxyz(R0.T).tolist(),
                "per_kp_err_px": np.asarray(err0_kp, dtype=float).tolist(),
                "per_kp_conf": np.asarray(conf_kp, dtype=float).tolist(),
                "per_kp_vis": np.asarray(vis_inl, dtype=int).tolist(),
                **({"SPEED_score": float(speed_pre[-1])} if speed_pre else {}),
            },
            "refine": refine_info,
            "final": {
                "E_t_m": float(E1),
                "e_t": float(e1) if np.isfinite(e1) else None,
                "e_q_rad": float(q1),
                "SLAB": float(s1) if np.isfinite(s1) else None,
                "RMSE_px_inliers": float(r1) if np.isfinite(r1) else None,
                "t": np.asarray(t_fin, dtype=float).tolist(),
                "q_wxyz": R_to_quat_wxyz(R_fin.T).tolist(),
                **({"SPEED_score": float(speed_fin[-1])} if speed_fin else {}),
            }
        })

    # -------------------------
    # Totals / timing
    # -------------------------
    total_ransac = total_time_stats(np.array(t_ransac, dtype=float))
    total_sqpnp = total_time_stats(np.array(t_sqpnp, dtype=float))
    total_refine = total_time_stats(np.array(t_ref, dtype=float))

    total_pnp_sec = float(
        total_ransac["total_sec"] + total_sqpnp["total_sec"] + total_refine["total_sec"])

    eval_wall_t1 = time.perf_counter()
    eval_wall_sec = float(eval_wall_t1 - eval_wall_t0)

    n_success = len(detailed_results)
    eval_fps_wall = (n_success / eval_wall_sec) if eval_wall_sec > 0 else None
    eval_fps_pnp_only = (
        n_success / total_pnp_sec) if total_pnp_sec > 0 else None

    summary = {
        "method": "UNIFIED: YOLO(GPU)->RANSAC(EPNP)->SQPNP->LM(refine,CPU) [+ dynamic schedule + fallback]",
        "chosen_gt_convention": chosen_conv,
        "auto_detect_medians_rad": medians,

        "attempted": int(attempted),
        "success": int(n_success),
        "missing_predictions": int(missing_pred),
        "skipped": int(skipped),
        "pose_fail": int(pose_fail),

        "tiers": tier_counts,

        "refine_enabled": (not no_refine),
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
            **({"SPEED_score": stats_dict(speed_pre)} if speed_pre else {}),
        },
        "FINAL_stats": {
            "E_t_m": stats_dict(Et_fin),
            "e_t": stats_dict(et_fin),
            "e_q_rad": stats_dict(eq_fin),
            "SLAB": stats_dict(slab_fin),
            "RMSE_px_inliers": stats_dict(rmse_fin),
            **({"SPEED_score": stats_dict(speed_fin)} if speed_fin else {}),
        },

        "timing": {
            "PnP_RANSAC": {**stats_dict(np.array(t_ransac, dtype=float)), **total_ransac},
            "PnP_SQPNP":  {**stats_dict(np.array(t_sqpnp, dtype=float)),  **total_sqpnp},
            "Refine_LM":  {**stats_dict(np.array(t_ref, dtype=float)),    **total_refine},
            "PnP_total_sec": float(total_pnp_sec),
            "evaluation_wall_total_sec": float(eval_wall_sec),
            "evaluation_fps_wall": float(eval_fps_wall) if eval_fps_wall is not None else None,
            "evaluation_fps_pnp_only": float(eval_fps_pnp_only) if eval_fps_pnp_only is not None else None,
        },

        "cfg": {**cfg.__dict__},
        "detailed_results": detailed_results,
    }

    with open(out_json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # -------------------------
    # Prints
    # -------------------------
    print("\n" + "=" * 90)
    print(
        f"[CPU] attempted={attempted}  success={n_success}  missing_pred={missing_pred}  skipped={skipped}  pose_fail={pose_fail}")
    print(f"[CPU] tiers: {tier_counts}")
    print(
        f"[CPU] REFINE: enabled={not no_refine}  success={refined_ok}/{n_success}  accepted={refined_accepted}/{n_success}")
    print(f"[CPU] GT convention chosen: {chosen_conv}")
    print("=" * 90)

    print("\n[CPU] ERRORS (BASELINE)")
    print(fmt_stats_line("E_t", Et_pre, "m"))
    print(fmt_stats_line("e_t", et_pre, "-"))
    print(fmt_stats_line("e_q", eq_pre, "rad"))
    print(fmt_stats_line("SLAB", slab_pre, "-"))
    print(fmt_stats_line("RMSE", rmse_pre, "px"))
    if speed_pre:
        print(fmt_stats_line("SPEED_score", speed_pre, "-"))

    print("\n[CPU] ERRORS (FINAL)")
    print(fmt_stats_line("E_t", Et_fin, "m"))
    print(fmt_stats_line("e_t", et_fin, "-"))
    print(fmt_stats_line("e_q", eq_fin, "rad"))
    print(fmt_stats_line("SLAB", slab_fin, "-"))
    print(fmt_stats_line("RMSE", rmse_fin, "px"))
    if speed_fin:
        print(fmt_stats_line("SPEED_score", speed_fin, "-"))

    print("\n[CPU] TIMING (per-call)")
    print(fmt_timing_line("PnP (RANSAC EPnP)", t_ransac))
    print(fmt_timing_line("PnP (SQPNP on tiered inliers)", t_sqpnp))
    if not no_refine:
        print(fmt_timing_line("Refine (weighted LM)", t_ref))

    print("\n[CPU] TOTAL TIMING (seconds)")
    print(
        f"RANSAC total     : {total_ransac['total_sec']:.3f} s  (N={total_ransac['N']})")
    print(
        f"SQPNP total      : {total_sqpnp['total_sec']:.3f} s  (N={total_sqpnp['N']})")
    if not no_refine:
        print(
            f"Refine total     : {total_refine['total_sec']:.3f} s  (N={total_refine['N']})")
    print(f"PnP stage TOTAL  : {total_pnp_sec:.3f} s")
    if eval_fps_wall is not None:
        print(
            f"EVAL wall TOTAL  : {eval_wall_sec:.3f} s  -> FPS(wall)={eval_fps_wall:.3f}")
    if eval_fps_pnp_only is not None:
        print(f"EVAL FPS(PnP-only): {eval_fps_pnp_only:.3f}")
    print(f"\n[CPU] Saved JSON: {out_json_path}")
    print("=" * 90 + "\n")

    return summary

# =============================================================================
# --------------------------------- MAIN --------------------------------------
# =============================================================================


def main():
    p = argparse.ArgumentParser(
        "Unified YOLO(GPU) + Eval/Refine(CPU) + Timing")

    # --- inference ---
    p.add_argument("--model", required=True, help="Path to YOLO best.pt")
    p.add_argument("--images", required=True,
                   help="Directory with input images")
    p.add_argument("--pred_dir", required=True,
                   help="Directory to save YOLO-like txt predictions")
    p.add_argument("--yolo_conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--kp_vis_thr", type=float, default=0.5)
    p.add_argument("--count_only_detected", action="store_true")
    p.add_argument(
        "--selection", choices=["kpt_mean", "kpt_min", "kpt_p25", "bbox"], default="kpt_mean")
    p.add_argument("--device", default="0",
                   help="Ultralytics device string, e.g. '0' or '0,1'")
    p.add_argument("--half", action="store_true",
                   help="Use FP16 inference if supported")

    # --- bbox zoom TTA (inference) ---
    p.add_argument("--bbox_tta", action="store_true",
                   help="Enable bbox random-zoom TTA")
    p.add_argument("--tta_n", type=int, default=5)
    p.add_argument("--tta_scale_min", type=float, default=1.10)
    p.add_argument("--tta_scale_max", type=float, default=1.35)
    p.add_argument("--tta_jitter", type=float, default=0.03)

    # --- eval/refine ---
    p.add_argument("--camera", required=True, help="camera.json")
    p.add_argument("--ground_truth", required=True, help="GT annotations json")
    p.add_argument("--out_json", required=True, help="Output json summary")
    p.add_argument("--auto_samples", type=int, default=400)

    p.add_argument("--no_refine", action="store_true")
    p.add_argument("--no_retrim", action="store_true")

    p.add_argument("--ransac_reproj_px", type=float, default=12.0)
    p.add_argument("--ransac_iters", type=int, default=1500)
    p.add_argument("--ransac_conf", type=float, default=0.999)
    p.add_argument("--min_inliers", type=int, default=6)

    p.add_argument("--conf_sigma_px", type=float, default=10.0)
    p.add_argument("--conf_min", type=float, default=0.05)

    p.add_argument("--refine_min_kpts", type=int, default=6)
    p.add_argument(
        "--refine_loss", choices=["linear", "huber", "soft_l1", "cauchy"], default="huber")
    p.add_argument("--refine_huber_delta", type=float, default=3.0)
    p.add_argument("--refine_max_nfev", type=int, default=30)
    p.add_argument("--w_vis2", type=float, default=1.0)
    p.add_argument("--w_vis1", type=float, default=0.6)

    p.add_argument("--trim_frac", type=float, default=0.20)
    p.add_argument("--min_after_trim", type=int, default=6)

    p.add_argument("--accept_eps", type=float, default=1e-4)

    p.add_argument("--min_inliers_schedule", type=str, default="")
    p.add_argument("--fallback_on_fail", action="store_true")
    p.add_argument("--fallback_method", choices=[
                   "EPNP", "ITERATIVE", "SQPnP"], default="EPNP")

    # Optional: write a global report JSON with both inference+eval timing
    p.add_argument("--out_report_json", default=None,
                   help="Optional: write unified report JSON with inference+eval")

    args = p.parse_args()

    pipeline_wall_t0 = time.perf_counter()

    # -----------------------------
    # (GPU) inference
    # -----------------------------
    infer_summary = yolo_inference_gpu(
        model_path=args.model,
        images_dir=args.images,
        output_dir=args.pred_dir,
        conf_threshold=args.yolo_conf,
        img_size=args.imgsz,
        kp_vis_thr=args.kp_vis_thr,
        count_only_detected=args.count_only_detected,
        selection=args.selection,
        device=args.device,
        half=args.half,
        bbox_tta=args.bbox_tta,
        tta_n=args.tta_n,
        tta_scale_min=args.tta_scale_min,
        tta_scale_max=args.tta_scale_max,
        tta_jitter=args.tta_jitter,
    )

    # -----------------------------
    # (CPU) eval+refine
    # -----------------------------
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
        min_inliers_schedule=args.min_inliers_schedule,
        fallback_on_fail=args.fallback_on_fail,
        fallback_method=args.fallback_method,
    )

    eval_summary = evaluate_cpu(
        camera_json=args.camera,
        ground_truth_json=args.ground_truth,
        predictions_dir=args.pred_dir,
        output_json=args.out_json,
        auto_samples=args.auto_samples,
        cfg=cfg,
        no_refine=args.no_refine,
    )

    pipeline_wall_t1 = time.perf_counter()
    pipeline_wall_sec = float(pipeline_wall_t1 - pipeline_wall_t0)

    # Combined FPS for the whole pipeline (rough): successful eval samples / total pipeline wall
    n_success = int(eval_summary.get("success", 0))
    pipeline_fps = (
        n_success / pipeline_wall_sec) if pipeline_wall_sec > 0 else None

    print("\n" + "#" * 90)
    print("[PIPELINE] TOTAL WALL-CLOCK")
    print(f"Pipeline wall total: {pipeline_wall_sec:.3f} s")
    if pipeline_fps is not None:
        print(
            f"Pipeline throughput (success / wall): {pipeline_fps:.3f} FPS  (success={n_success})")
    print("#" * 90 + "\n")

    if args.out_report_json is not None:
        out_report = Path(args.out_report_json)
        out_report.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "inference": infer_summary,
            "evaluation": eval_summary,
            "pipeline": {
                "pipeline_wall_total_sec": pipeline_wall_sec,
                "pipeline_fps_success_over_wall": float(pipeline_fps) if pipeline_fps is not None else None,
            }
        }
        out_report.write_text(json.dumps(report, indent=2))
        print(f"[PIPELINE] Saved unified report JSON: {out_report.resolve()}")


if __name__ == "__main__":
    main()
