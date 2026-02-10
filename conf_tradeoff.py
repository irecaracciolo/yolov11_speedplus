import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from scipy.spatial.transform import Rotation


# =======================
#  TANGO GEOMETRY (come nel tuo eval)
# =======================
tango_keypoints = np.array([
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
    [0.305, -0.579, 0.2515],
], dtype=float)


# =======================
# CAMERA / QUAT UTILS
# =======================
def load_camera(camera_json: str):
    with open(camera_json, "r") as f:
        cam = json.load(f)
    K = np.array(cam["cameraMatrix"], dtype=float)
    W = int(cam["Nu"])
    H = int(cam["Nv"])
    return K, W, H


def R_to_quat(R):
    """Return [w, x, y, z]"""
    rot = Rotation.from_matrix(R)
    q_xyzw = rot.as_quat()  # [x, y, z, w]
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)


def normalize_quat(q):
    q = np.asarray(q, dtype=float).reshape(-1)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / n


def quat_angle_error_rad(q_true, q_pred):
    q_true = normalize_quat(q_true)
    q_pred = normalize_quat(q_pred)
    dot = float(np.dot(q_true, q_pred))
    dot = abs(dot)
    dot = np.clip(dot, -1.0, 1.0)
    return float(2.0 * np.arccos(dot))


# =======================
# PnP / RMSE
# =======================
def solve_pnp(keypoints_2d, keypoints_3d, K, method=cv2.SOLVEPNP_ITERATIVE):
    pts_2d = np.asarray(keypoints_2d, dtype=np.float32)
    pts_3d = np.asarray(keypoints_3d, dtype=np.float32)

    success, rvec, tvec = cv2.solvePnP(pts_3d, pts_2d, K, None, flags=method)
    if not success:
        return False, None, None

    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(-1).astype(float)
    return True, R.astype(float), t


def reprojection_rmse(R, t, pts3d, pts2d, K):
    rvec, _ = cv2.Rodrigues(R.astype(np.float64))
    proj, _ = cv2.projectPoints(
        np.asarray(pts3d, dtype=np.float32),
        rvec,
        np.asarray(t, dtype=np.float64).reshape(3, 1),
        K,
        None
    )
    proj = proj.reshape(-1, 2)
    pts2d = np.asarray(pts2d, dtype=float)
    err = proj - pts2d
    rmse = np.sqrt(np.mean(np.sum(err**2, axis=1)))
    return float(rmse)


def compute_slab_metrics(q_true, t_true, q_pred, t_pred):
    t_true = np.asarray(t_true, dtype=float).reshape(3)
    t_pred = np.asarray(t_pred, dtype=float).reshape(3)

    E_t = float(np.linalg.norm(t_true - t_pred))
    denom = float(np.linalg.norm(t_true))
    e_t = float(E_t / denom) if denom > 1e-12 else np.nan
    e_q = quat_angle_error_rad(q_true, q_pred)
    slab = float(e_t + e_q) if np.isfinite(e_t) else np.nan
    return E_t, e_t, e_q, slab


# =======================
# YOLO PRED LOADER (formato identico al tuo eval)
# =======================
def load_yolo_predictions(label_file, W, H, n_kpts=11, keep_occluded=True):
    text = Path(label_file).read_text().strip()
    if not text:
        raise ValueError("File vuoto")

    lines = text.splitlines()
    expect_kp = 3 * n_kpts

    best_parts = None
    best_conf = -1.0
    best_kp_start = None

    for line in lines:
        parts = line.split()
        L = len(parts)

        # A) cls x y w h conf kp...
        if L == 1 + 4 + 1 + expect_kp:
            bbox_conf = float(parts[5])
            kp_start = 6
        # B) cls x y w h kp...
        elif L == 1 + 4 + expect_kp:
            bbox_conf = 1.0
            kp_start = 5
        else:
            raise ValueError(f"Formato inatteso: len={L} in {label_file}")

        if bbox_conf > best_conf:
            best_conf = bbox_conf
            best_parts = parts
            best_kp_start = kp_start

    kp_data = best_parts[best_kp_start:]

    keypoints_2d = np.zeros((n_kpts, 2), dtype=float)
    vis = np.zeros((n_kpts,), dtype=int)

    for k in range(n_kpts):
        x_norm = float(kp_data[3*k + 0])
        y_norm = float(kp_data[3*k + 1])
        v = int(float(kp_data[3*k + 2]))  # 0/1/2

        u = x_norm * (W - 1)
        vv = y_norm * (H - 1)

        keypoints_2d[k] = [u, vv]
        vis[k] = v

    mask = (vis > 0) if keep_occluded else (vis == 2)
    return keypoints_2d, vis, mask


# =======================
# INFERENCE (derivata dal tuo yolo_inference.py)
# =======================
def run_yolo_inference(model, images_dir: Path, output_dir: Path, conf: float, imgsz: int):
    output_dir.mkdir(parents=True, exist_ok=True)

    exts = [".jpg", ".jpeg", ".png", ".bmp"]
    image_files = []
    for ext in exts:
        image_files += list(images_dir.glob(f"*{ext}"))
        image_files += list(images_dir.glob(f"*{ext.upper()}"))
    image_files = sorted(image_files)

    processed = 0
    skipped_read = 0
    skipped_nodet = 0

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            skipped_read += 1
            continue
        H, W = img.shape[:2]

        results = model.predict(source=str(img_path),
                                conf=conf, imgsz=imgsz, verbose=False)
        result = results[0]

        if len(result.boxes) == 0:
            skipped_nodet += 1
            continue

        best_idx = result.boxes.conf.argmax()
        box = result.boxes[best_idx]
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

        bbox_w = x2 - x1
        bbox_h = y2 - y1
        bbox_x = x1 + bbox_w / 2.0
        bbox_y = y1 + bbox_h / 2.0

        bbox_x_norm = bbox_x / W
        bbox_y_norm = bbox_y / H
        bbox_w_norm = bbox_w / W
        bbox_h_norm = bbox_h / H

        keypoints_xy = result.keypoints.xy[best_idx].cpu().numpy()
        keypoints_conf = result.keypoints.conf[best_idx].cpu().numpy()

        class_id = int(box.cls[0])
        line_parts = [class_id, bbox_x_norm,
                      bbox_y_norm, bbox_w_norm, bbox_h_norm]

        # NB: qui scriviamo anche la bbox conf per permettere al loader di scegliere best line
        bbox_conf = float(result.boxes.conf[best_idx].cpu().numpy())
        line_parts.append(bbox_conf)

        for (x, y), c in zip(keypoints_xy, keypoints_conf):
            x_norm = float(np.clip(x / W, 0.0, 1.0))
            y_norm = float(np.clip(y / H, 0.0, 1.0))

            # stesso mapping che usavi
            if c > 0.5:
                vis = 2
            elif c > 0.0:
                vis = 1
            else:
                vis = 0

            line_parts.extend([x_norm, y_norm, int(vis)])

        out_file = output_dir / f"{img_path.stem}.txt"
        line_str = " ".join(f"{p:.6f}" if isinstance(
            p, float) else str(p) for p in line_parts)
        out_file.write_text(line_str + "\n")
        processed += 1

    stats = {
        "num_images_found": int(len(image_files)),
        "processed": int(processed),
        "skipped_read": int(skipped_read),
        "skipped_nodet": int(skipped_nodet),
    }
    return stats


# =======================
# EVAL (derivata dal tuo pnp_eval_speedplus_new.py)
# =======================
def evaluate_pnp(camera_json, ground_truth_json, predictions_dir,
                 keep_occluded=True):
    K, W, H = load_camera(camera_json)
    with open(ground_truth_json, "r") as f:
        annotations = json.load(f)

    missing_pred = 0
    failed_pnp = 0
    skipped_few_kpts = 0

    Et_list, et_list, eq_list, slab_list, rmse_list = [], [], [], [], []

    for ann in annotations:
        stem = Path(ann["filename"]).stem
        pred_file = Path(predictions_dir) / f"{stem}.txt"
        if not pred_file.exists():
            missing_pred += 1
            continue

        q_true = np.array(ann["q_vbs2tango_true"], dtype=float)
        t_true = np.array(ann["r_Vo2To_vbs_true"], dtype=float)

        try:
            keypoints_2d, vis, mask = load_yolo_predictions(
                pred_file, W, H, n_kpts=len(tango_keypoints), keep_occluded=keep_occluded
            )
        except Exception:
            missing_pred += 1
            continue

        if int(mask.sum()) < 4:
            skipped_few_kpts += 1
            continue

        kpts_2d = keypoints_2d[mask]
        kpts_3d = tango_keypoints[mask]

        ok, R_pred, t_pred = solve_pnp(kpts_2d, kpts_3d, K)
        if not ok:
            failed_pnp += 1
            continue

        q_pred = R_to_quat(R_pred)
        E_t, e_t, e_q, slab = compute_slab_metrics(
            q_true, t_true, q_pred, t_pred)
        rmse_px = reprojection_rmse(R_pred, t_pred, kpts_3d, kpts_2d, K)

        Et_list.append(E_t)
        et_list.append(e_t)
        eq_list.append(e_q)
        slab_list.append(slab)
        rmse_list.append(rmse_px)

    total = len(annotations)
    success = len(slab_list)

    def safe_stats(arr):
        arr = np.asarray(arr, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return {"N": 0}
        return {
            "N": int(arr.size),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p90": float(np.percentile(arr, 90)),
        }

    summary = {
        "total_images_gt": int(total),
        "missing_predictions": int(missing_pred),
        "skipped_few_keypoints": int(skipped_few_kpts),
        "failed_pnp": int(failed_pnp),
        "successful_evaluations": int(success),
        "coverage_success": float(success / total) if total > 0 else 0.0,
        "E_t_m": safe_stats(Et_list),
        "e_t": safe_stats(et_list),
        "e_q_rad": safe_stats(eq_list),
        "SLAB": safe_stats(slab_list),
        "reprojection_rmse_px": safe_stats(rmse_list),
    }
    return summary


# =======================
# PLOTS
# =======================
def plot_tradeoff(rows, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)

    confs = [r["conf"] for r in rows]
    missing = [r["missing_predictions"] for r in rows]
    coverage = [r["coverage_success"] for r in rows]
    slab_med = [r["SLAB_median"] for r in rows]
    rmse_med = [r["rmse_median"] for r in rows]

    # 1) conf vs missing
    plt.figure()
    plt.plot(confs, missing, marker="o")
    plt.xlabel("conf")
    plt.ylabel("missing predictions (#)")
    plt.title("Trade-off: conf vs missing predictions")
    plt.grid(True)
    plt.savefig(outdir / "conf_vs_missing.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 2) conf vs SLAB median
    plt.figure()
    plt.plot(confs, slab_med, marker="o")
    plt.xlabel("conf")
    plt.ylabel("SLAB median")
    plt.title("Trade-off: conf vs SLAB (median)")
    plt.grid(True)
    plt.savefig(outdir / "conf_vs_slab_median.png",
                dpi=200, bbox_inches="tight")
    plt.close()

    # 3) coverage vs SLAB median (frontiera di Pareto “visiva”)
    plt.figure()
    plt.plot(coverage, slab_med, marker="o")
    for r in rows:
        plt.annotate(f'{r["conf"]:.2f}',
                     (r["coverage_success"], r["SLAB_median"]))
    plt.xlabel("coverage (successful / total)")
    plt.ylabel("SLAB median")
    plt.title("Trade-off: coverage vs SLAB (median)")
    plt.grid(True)
    plt.savefig(outdir / "coverage_vs_slab_median.png",
                dpi=200, bbox_inches="tight")
    plt.close()

    # 4) coverage vs RMSE median
    plt.figure()
    plt.plot(coverage, rmse_med, marker="o")
    for r in rows:
        plt.annotate(f'{r["conf"]:.2f}',
                     (r["coverage_success"], r["rmse_median"]))
    plt.xlabel("coverage (successful / total)")
    plt.ylabel("RMSE reprojection median [px]")
    plt.title("Trade-off: coverage vs reprojection RMSE (median)")
    plt.grid(True)
    plt.savefig(outdir / "coverage_vs_rmse_median.png",
                dpi=200, bbox_inches="tight")
    plt.close()


# =======================
# MAIN
# =======================
def main():
    ap = argparse.ArgumentParser(
        "Sweep conf + trade-off plots (YOLO -> PnP -> metrics)")
    ap.add_argument("--model", required=True, help="best.pt")
    ap.add_argument("--camera", required=True, help="camera.json")
    ap.add_argument("--ground_truth", required=True,
                    help="json GT (list of anns)")
    ap.add_argument("--images", required=True,
                    help="folder images to run inference on")
    ap.add_argument("--out_root", required=True, help="root output folder")
    ap.add_argument("--confs", default="0.25,0.10,0.05,0.03,0.01",
                    help="comma-separated list")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--only_visible", action="store_true",
                    help="use only vis==2")
    args = ap.parse_args()

    confs = [float(x.strip()) for x in args.confs.split(",") if x.strip()]
    keep_occluded = not args.only_visible

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading model: {args.model}")
    model = YOLO(args.model)

    rows = []

    for conf in confs:
        tag = f"conf_{conf:.3f}".replace(".", "p")
        pred_dir = out_root / "predictions" / tag
        summary_file = out_root / "summaries" / f"{tag}.json"
        summary_file.parent.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*70}")
        print(f"[RUN] conf={conf} -> {tag}")
        print(f"{'='*70}")

        inf_stats = run_yolo_inference(
            model=model,
            images_dir=Path(args.images),
            output_dir=pred_dir,
            conf=conf,
            imgsz=args.imgsz
        )
        print(f"[INFO] Inference stats: {inf_stats}")

        eval_summary = evaluate_pnp(
            camera_json=args.camera,
            ground_truth_json=args.ground_truth,
            predictions_dir=str(pred_dir),
            keep_occluded=keep_occluded
        )

        # merge + flatten key numbers for CSV/plots
        row = {
            "conf": conf,
            "num_images_found": inf_stats["num_images_found"],
            "processed_txt": inf_stats["processed"],
            "skipped_read": inf_stats["skipped_read"],
            "skipped_nodet": inf_stats["skipped_nodet"],
            **eval_summary,
            "SLAB_median": eval_summary["SLAB"].get("median", np.nan),
            "rmse_median": eval_summary["reprojection_rmse_px"].get("median", np.nan),
        }
        rows.append(row)

        summary_file.write_text(json.dumps(row, indent=2))
        print(f"[OK] Summary saved: {summary_file}")

    # save CSV
    csv_path = out_root / "tradeoff_summary.csv"
    keys = [
        "conf",
        "num_images_found", "processed_txt", "skipped_read", "skipped_nodet",
        "total_images_gt", "missing_predictions", "skipped_few_keypoints", "failed_pnp",
        "successful_evaluations", "coverage_success",
        "SLAB_median", "rmse_median",
        "SLAB", "reprojection_rmse_px", "e_t", "e_q_rad"
    ]
    with open(csv_path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            vals = []
            for k in keys:
                v = r.get(k, "")
                if isinstance(v, (dict, list)):
                    v = json.dumps(v)
                vals.append(str(v))
            f.write(",".join(vals) + "\n")
    print(f"[OK] CSV saved: {csv_path}")

    # plots
    plot_dir = out_root / "plots"
    plot_tradeoff(rows, plot_dir)
    print(f"[OK] Plots saved in: {plot_dir}")


if __name__ == "__main__":
    main()
