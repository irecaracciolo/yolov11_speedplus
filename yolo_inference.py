import time
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def make_zoom_crop(img, x1, y1, x2, y2, scale=1.2, jitter=0.05):
    """
    Ritorna: crop_img, (cx1,cy1) offset del crop nell'immagine originale
    """
    H, W = img.shape[:2]
    bw = x2-x1
    bh = y2-y1
    cx = (x1+x2)/2.0
    cy = (y1+y2)/2.0

    # jitter relativo alla bbox
    jx = (np.random.uniform(-jitter, jitter)*bw)
    jy = (np.random.uniform(-jitter, jitter)*bh)
    cx += jx
    cy += jy

    # scala
    bw2 = bw * scale
    bh2 = bh * scale

    nx1 = int(np.floor(cx-bw2/2.0))
    ny1 = int(np.floor(cy-bh2/2.0))
    nx2 = int(np.ceil(cx+bw2/2.0))
    ny2 = int(np.ceil(cy+bh2/2.0))

    # padding se esce
    pad_l = max(0, -nx1)
    pad_t = max(0, -ny1)
    pad_r = max(0, nx2-W)
    pad_b = max(0, ny2-H)

    if pad_l or pad_t or pad_r or pad_b:
        img_pad = cv2.copyMakeBorder(
            img, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0))
        nx1 += pad_l
        nx2 += pad_l
        ny1 += pad_t
        ny2 += pad_t
    else:
        img_pad = img

    crop = img_pad[ny1:ny2, nx1:nx2].copy()
    # offset del crop rispetto all'immagine originale (senza padding)
    ox = nx1 - pad_l
    oy = ny1 - pad_t
    return crop, ox, oy


def remap_kpts_to_full(kpts_xy_crop, ox, oy):
    # kpts_xy_crop:(K,2) in pixel coords del crop
    k = np.asarray(kpts_xy_crop, dtype=float).copy()
    k[:, 0] += ox
    k[:, 1] += oy
    return k


def remap_bbox_to_full(x1c, y1c, x2c, y2c, ox, oy):
    return x1c+ox, y1c+oy, x2c+ox, y2c+oy


def _to_numpy(x):
    """Best-effort conversion to numpy."""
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

    # bbox conf
    bbox_conf = None
    try:
        bbox_conf = _to_numpy(result.boxes.conf).reshape(-1)  # (N,)
    except Exception:
        bbox_conf = None

    # keypoint conf (N,K) if available
    kpt_conf = None
    if (result.keypoints is not None) and hasattr(result.keypoints, "conf") and (result.keypoints.conf is not None):
        try:
            kpt_conf = _to_numpy(result.keypoints.conf)  # expected (N,K)
            if kpt_conf is not None:
                kpt_conf = np.asarray(kpt_conf, dtype=float)
                if kpt_conf.ndim == 1:
                    # sometimes (K,) if only one det; normalize to (1,K)
                    kpt_conf = kpt_conf.reshape(1, -1)
        except Exception:
            kpt_conf = None

    # If kpt_conf is available and has N rows, use it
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
        info["scores"] = scores
        return best_idx, info

    # Fallback to bbox conf
    if bbox_conf is not None and bbox_conf.size == n:
        best_idx = int(np.argmax(bbox_conf))
        info["mode"] = "bbox"
        info["scores"] = bbox_conf
        return best_idx, info

    # Final fallback
    return 0, {"mode": "fallback0"}


def run_inference(
    model_path,
    images_dir,
    output_dir,
    conf_threshold=0.05,
    img_size=640,
    kp_vis_thr=0.5,
    count_only_detected=False,
    selection="kpt_mean",
):
    """
    YOLOv11 pose inference + save predictions as YOLO-like .txt:

    Format (one line per image):
      class_id bbox_xc bbox_yc bbox_w bbox_h  kp1_x kp1_y kp1_vis ... kpN_x kpN_y kpN_vis

    Notes:
    - bbox + keypoints are normalized in [0,1]
    - kp_vis is mapped from keypoint confidence:
        conf > kp_vis_thr -> 2
        conf > 0          -> 1
        conf == 0         -> 0
      If kpt conf is unavailable, vis is set to 2 for all keypoints.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading model: {model_path}")
    model = YOLO(model_path)

    # Params count (best-effort: model.model is a torch module)
    try:
        n_params = sum(p.numel() for p in model.model.parameters())
        n_params_trainable = sum(
            p.numel() for p in model.model.parameters() if p.requires_grad)
        print(f"[INFO] Model parameters:     {n_params:,}")
        print(f"[INFO] Trainable parameters: {n_params_trainable:,}")
    except Exception as e:
        print(f"[WARNING] Could not count parameters: {e}")

    images_path = Path(images_dir)
    exts = [".jpg", ".jpeg", ".png", ".bmp"]
    image_files = []
    for ext in exts:
        image_files.extend(images_path.glob(f"*{ext}"))
        image_files.extend(images_path.glob(f"*{ext.upper()}"))
    image_files = sorted(image_files)

    print(f"[INFO] Found {len(image_files)} images in: {images_dir}")
    print(f"[INFO] Output dir: {output_path.resolve()}")
    print(
        f"[INFO] conf={conf_threshold} imgsz={img_size} kp_vis_thr={kp_vis_thr} selection={selection}")
    print(f"{'='*60}")

    if not image_files:
        print("[ERROR] No images found.")
        return

    # Warm-up (not timed)
    img0 = cv2.imread(str(image_files[0]))
    if img0 is not None:
        _ = model.predict(source=img0, conf=conf_threshold,
                          imgsz=img_size, verbose=False)

    processed = 0
    skipped_read = 0
    skipped_nodet = 0
    skipped_nokpts = 0

    total_infer_time = 0.0
    n_timed = 0

    # Small debug counters to know how often we used which selection
    sel_modes = {}

    for idx, img_path in enumerate(image_files):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[SKIP] Cannot read: {img_path.name}")
            skipped_read += 1
            continue

        H, W = img.shape[:2]

        # --- timed inference ---
        t0 = time.perf_counter()
        results = model.predict(
            source=img,
            conf=conf_threshold,
            imgsz=img_size,
            verbose=False
        )
        t1 = time.perf_counter()

        result = results[0]

        # timing counts
        has_det = (result.boxes is not None) and (len(result.boxes) > 0)
        if (not count_only_detected) or has_det:
            total_infer_time += (t1 - t0)
            n_timed += 1

        if not has_det:
            skipped_nodet += 1
            continue

        # Keypoints must exist
        if result.keypoints is None or result.keypoints.xy is None:
            skipped_nokpts += 1
            continue

        # Select best detection
        best_idx, sel_info = _select_best_det(result, selection=selection)
        if best_idx is None:
            skipped_nodet += 1
            continue

        sel_mode = sel_info.get("mode", "unknown")
        sel_modes[sel_mode] = sel_modes.get(sel_mode, 0) + 1

        # Extract bbox
        box = result.boxes[best_idx]
        xyxy = _to_numpy(box.xyxy)[0]  # (4,)
        x1, y1, x2, y2 = map(float, xyxy)

        bbox_w = float(x2 - x1)
        bbox_h = float(y2 - y1)
        bbox_xc = float(x1 + bbox_w / 2.0)
        bbox_yc = float(y1 + bbox_h / 2.0)

        bbox_xc_norm = float(np.clip(bbox_xc / W, 0.0, 1.0))
        bbox_yc_norm = float(np.clip(bbox_yc / H, 0.0, 1.0))
        bbox_w_norm = float(np.clip(bbox_w / W, 0.0, 1.0))
        bbox_h_norm = float(np.clip(bbox_h / H, 0.0, 1.0))

        # class id
        try:
            class_id = int(_to_numpy(box.cls)[0])
        except Exception:
            class_id = 0

        # Keypoints xy for the chosen detection: (K,2) in pixels
        keypoints_xy = _to_numpy(result.keypoints.xy)[best_idx]  # (K,2)
        keypoints_xy = np.asarray(keypoints_xy, dtype=float)

        # Keypoints confidence (K,) if available
        if hasattr(result.keypoints, "conf") and result.keypoints.conf is not None:
            kconf_all = _to_numpy(result.keypoints.conf)
            if kconf_all is not None:
                kconf_all = np.asarray(kconf_all, dtype=float)
                if kconf_all.ndim == 1:
                    keypoints_conf = kconf_all
                else:
                    keypoints_conf = kconf_all[best_idx]
            else:
                keypoints_conf = np.ones((keypoints_xy.shape[0],), dtype=float)
        else:
            keypoints_conf = np.ones((keypoints_xy.shape[0],), dtype=float)

        # Build output line
        line_parts = [class_id, bbox_xc_norm,
                      bbox_yc_norm, bbox_w_norm, bbox_h_norm]

        for (x, y), conf in zip(keypoints_xy, keypoints_conf):
            x_norm = float(np.clip(x / W, 0.0, 1.0))
            y_norm = float(np.clip(y / H, 0.0, 1.0))

            c = float(conf)
            if c > kp_vis_thr:
                vis = 2
            elif c > 0.0:
                vis = 1
            else:
                vis = 0

            line_parts.extend([x_norm, y_norm, vis])

        out_file = output_path / f"{img_path.stem}.txt"
        line_str = " ".join(f"{p:.6f}" if isinstance(
            p, float) else str(p) for p in line_parts)
        out_file.write_text(line_str + "\n")

        processed += 1

        if (idx + 1) % 100 == 0:
            print(f"[INFO] Processed {idx+1}/{len(image_files)} images...")

    print(f"{'='*60}")
    print("[OK] INFERENCE DONE")
    print(f"Images total:     {len(image_files)}")
    print(f"Saved txt:        {processed}")
    print(f"Skipped (read):   {skipped_read}")
    print(f"Skipped (no det): {skipped_nodet}")
    print(f"Skipped (no kpt): {skipped_nokpts}")
    print(f"Output dir:       {output_path.resolve()}")

    if sel_modes:
        print("[INFO] Selection modes used:")
        for k, v in sorted(sel_modes.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  - {k}: {v}")

    if n_timed > 0 and total_infer_time > 0:
        avg_ms = 1000.0 * total_infer_time / n_timed
        fps = n_timed / total_infer_time
        mode = "detected-only" if count_only_detected else "all-frames"
        print(f"[INFO] Timing mode: {mode}")
        print(f"[INFO] Avg inference time: {avg_ms:.2f} ms/frame")
        print(f"[INFO] Inference speed:   {fps:.2f} FPS")
    else:
        print("[WARNING] Timing not available (n_timed=0).")

    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description="YOLOv11 pose inference: save predictions as YOLO-like txt + report params/FPS"
    )
    parser.add_argument("--model", required=True, help="Path to best.pt")
    parser.add_argument("--images", required=True,
                        help="Directory with images")
    parser.add_argument("--output", required=True,
                        help="Directory to save txt predictions")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference image size")
    parser.add_argument("--kp_vis_thr", type=float, default=0.5,
                        help="Keypoint confidence threshold to map to vis=2 (default 0.5)")
    parser.add_argument("--count_only_detected", action="store_true",
                        help="If set, timing/FPS counts only frames with at least one detection")

    parser.add_argument(
        "--selection",
        choices=["kpt_mean", "kpt_min", "kpt_p25", "bbox"],
        default="kpt_mean",
        help="How to choose the best detection when multiple are present."
    )

    args = parser.parse_args()

    run_inference(
        model_path=args.model,
        images_dir=args.images,
        output_dir=args.output,
        conf_threshold=args.conf,
        img_size=args.imgsz,
        kp_vis_thr=args.kp_vis_thr,
        count_only_detected=args.count_only_detected,
        selection=args.selection,
    )


if __name__ == "__main__":
    main()

# YOLOv11-n: risultati nella cartella /train22/weights/best.pt
# YOLOv11-l: risultati nella cartelle /train23/weights/best.pt
# python yolo_inference.py  --model /nfs/home/caracciolo/keypoints/runs/pose/train22/weights/best.pt  --images ../dataset/speedplus_yolo/images/val/  --output ../dataset/speedplus_yolo/predictions/test/
