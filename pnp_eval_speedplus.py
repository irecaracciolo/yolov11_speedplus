import time
import argparse
import json
from pathlib import Path

import numpy as np
import cv2
from scipy.spatial.transform import Rotation


# =======================
#  TANGO GEOMETRY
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
# UTILS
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
    """
    e_q = 2 * arccos(| q · q_hat |)   (rad)
    """
    q_true = normalize_quat(q_true)
    q_pred = normalize_quat(q_pred)
    dot = float(np.dot(q_true, q_pred))
    dot = abs(dot)
    dot = np.clip(dot, -1.0, 1.0)
    return float(2.0 * np.arccos(dot))


# =======================
# PnP
# =======================
def solve_pnp(keypoints_2d, keypoints_3d, K, method=cv2.SOLVEPNP_ITERATIVE):
    pts_2d = np.asarray(keypoints_2d, dtype=np.float32)
    pts_3d = np.asarray(keypoints_3d, dtype=np.float32)

    success, rvec, tvec = cv2.solvePnP(pts_3d, pts_2d, K, None, flags=method)
    if not success:
        return False, None, None, None

    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(-1).astype(float)
    return True, R.astype(float), t, rvec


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


# =======================
# YOLO PREDICTIONS LOADER (VIS = 0/1/2)
# =======================
def load_yolo_predictions(label_file, W, H, n_kpts=11, keep_occluded=True):
    """
    Supported formats:
      - cls x y w h  (kp_x kp_y kp_vis) * n_kpts
      - cls x y w h conf  (kp_x kp_y kp_vis) * n_kpts
    If multiple lines: picks the one with max conf (if present), else first.
    """
    text = Path(label_file).read_text().strip()
    if not text:
        raise ValueError("File vuoto")

    lines = text.splitlines()
    expect_kp = 3 * n_kpts

    best_parts, best_conf, best_kp_start = None, -1.0, None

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

        # COERENTE con inference: x_norm = x/W, y_norm = y/H
        u = x_norm * W
        vv = y_norm * H

        keypoints_2d[k] = [u, vv]
        vis[k] = v

    # visibility-based mask
    mask_vis = (vis > 0) if keep_occluded else (vis == 2)

    # robust numeric + bounds mask
    finite = np.isfinite(keypoints_2d).all(axis=1)
    in_bounds = (keypoints_2d[:, 0] >= 0) & (keypoints_2d[:, 0] <= W) & \
                (keypoints_2d[:, 1] >= 0) & (keypoints_2d[:, 1] <= H)

    mask = mask_vis & finite & in_bounds
    return keypoints_2d, vis, mask


# =======================
# SPEED+ METRICS (SLAB)
# =======================
def compute_slab_metrics(q_true, t_true, q_pred, t_pred):
    """
    E_t  = ||t - t_hat||                 [m]
    e_t  = E_t / ||t||                   [-]
    e_q  = 2 arccos(|q · q_hat|)         [rad]
    SLAB = e_t + e_q
    """
    t_true = np.asarray(t_true, dtype=float).reshape(3)
    t_pred = np.asarray(t_pred, dtype=float).reshape(3)

    E_t = float(np.linalg.norm(t_true - t_pred))
    denom = float(np.linalg.norm(t_true))
    e_t = float(E_t / denom) if denom > 1e-12 else np.nan
    e_q = quat_angle_error_rad(q_true, q_pred)
    slab = float(e_t + e_q) if np.isfinite(e_t) else np.nan
    return E_t, e_t, e_q, slab


# =======================
# EVALUATION
# =======================
def evaluate_predictions(camera_json, ground_truth_json, predictions_dir,
                         output_results=None,
                         keep_occluded=True,
                         use_ransac=False,
                         ransac_reproj_err=8.0,
                         print_every=200):

    K, W, H = load_camera(camera_json)

    with open(ground_truth_json, "r") as f:
        annotations = json.load(f)

    print(f"\n{'='*60}")
    print("VALUTAZIONE SPEED+ - PnP + SLAB")
    print(f"{'='*60}")
    print(f"Camera:       {camera_json}")
    print(f"Ground truth:  {ground_truth_json}")
    print(f"Predictions:   {predictions_dir}")
    print(f"Num immagini:  {len(annotations)}")
    print(f"keep_occluded: {keep_occluded}")
    print(f"use_ransac:    {use_ransac}")
    print(f"{'='*60}\n")

    results = []
    Et_list, et_list, eq_list, slab_list = [], [], [], []
    reproj_rmses = []

    missing_pred = 0
    failed_pnp = 0
    skipped_few_kpts = 0

    # timing PnP
    total_pnp_time = 0.0
    n_pnp = 0

    for idx, ann in enumerate(annotations):
        image_id = ann["filename"]
        stem = Path(image_id).stem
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
        except Exception as e:
            print(f"[ERROR] {image_id}: parsing predizioni fallito -> {e}")
            continue

        if int(mask.sum()) < 4:
            skipped_few_kpts += 1
            continue

        kpts_2d = keypoints_2d[mask]
        kpts_3d = tango_keypoints[mask]

        # ---- PnP ----
        t0 = time.perf_counter()

        if use_ransac:
            pts_2d = kpts_2d.astype(np.float32)
            pts_3d = kpts_3d.astype(np.float32)

            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts_3d, pts_2d, K, None,
                reprojectionError=ransac_reproj_err,
                iterationsCount=100,
                confidence=0.99,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            if (not ok) or (inliers is None) or (len(inliers) < 4):
                failed_pnp += 1
                continue

            inl = inliers.reshape(-1)
            ok, R_pred, t_pred, _ = solve_pnp(pts_2d[inl], pts_3d[inl], K)
            if not ok:
                failed_pnp += 1
                continue

            used_2d = pts_2d[inl]
            used_3d = pts_3d[inl]
            num_used = int(len(inl))
        else:
            ok, R_pred, t_pred, _ = solve_pnp(kpts_2d, kpts_3d, K)
            if not ok:
                failed_pnp += 1
                continue

            used_2d = kpts_2d
            used_3d = kpts_3d
            num_used = int(mask.sum())

        t1 = time.perf_counter()
        total_pnp_time += (t1 - t0)
        n_pnp += 1

        q_pred = R_to_quat(R_pred)

        # ---- Metrics ----
        E_t, e_t, e_q, slab_i = compute_slab_metrics(
            q_true, t_true, q_pred, t_pred)
        rmse_px = reprojection_rmse(R_pred, t_pred, used_3d, used_2d, K)

        Et_list.append(E_t)
        et_list.append(e_t)
        eq_list.append(e_q)
        slab_list.append(slab_i)
        reproj_rmses.append(rmse_px)

        results.append({
            "filename": image_id,
            "num_keypoints_used": num_used,
            "reprojection_rmse_px": rmse_px,
            "E_t_m": E_t,
            "e_t": (float(e_t) if np.isfinite(e_t) else None),
            "e_q_rad": e_q,
            "SLAB_i": (float(slab_i) if np.isfinite(slab_i) else None),
            "q_true": q_true.tolist(),
            "t_true": t_true.tolist(),
            "q_pred": q_pred.tolist(),
            "t_pred": t_pred.tolist(),
        })

        if print_every and (idx + 1) % int(print_every) == 0:
            et_valid = np.array(et_list, dtype=float)
            slab_valid = np.array(slab_list, dtype=float)
            et_valid = et_valid[np.isfinite(et_valid)]
            slab_valid = slab_valid[np.isfinite(slab_valid)]
            print(f"[{idx+1}/{len(annotations)}] "
                  f"RMSE(px) med={np.median(reproj_rmses):.2f} | "
                  f"e_t med={np.median(et_valid):.4f} | "
                  f"e_q med={np.median(eq_list):.4f} rad | "
                  f"SLAB med={np.median(slab_valid):.4f}")

    # ---- Final stats ----
    print(f"\n{'='*60}")
    print("RISULTATI FINALI")
    print(f"{'='*60}")
    print(f"Immagini totali:            {len(annotations)}")
    print(f"Predizioni mancanti:        {missing_pred}")
    print(f"Skips (pochi keypoints):    {skipped_few_kpts}")
    print(f"PnP falliti:                {failed_pnp}")
    print(f"Valutate con successo:      {len(results)}")
    if n_pnp > 0 and total_pnp_time > 0:
        avg_pnp_ms = 1000.0 * total_pnp_time / n_pnp
        pnp_fps = n_pnp / total_pnp_time
        print(
            f"PnP timing:                 {avg_pnp_ms:.3f} ms/frame  ({pnp_fps:.2f} FPS)")
    print(f"{'='*60}")

    if len(results) == 0:
        print("[WARNING] Nessuna immagine valutata con successo!")
        return

    Et_arr = np.array(Et_list, dtype=float)
    et_arr = np.array(et_list, dtype=float)
    eq_arr = np.array(eq_list, dtype=float)
    slab_arr = np.array(slab_list, dtype=float)
    rmse_arr = np.array(reproj_rmses, dtype=float)

    et_valid = et_arr[np.isfinite(et_arr)]
    slab_valid = slab_arr[np.isfinite(slab_arr)]

    print(
        f"E_t [m]:   N={len(Et_arr)} mean={Et_arr.mean():.6f} median={np.median(Et_arr):.6f} p90={np.percentile(Et_arr, 90):.6f}")
    print(f"e_t [-]:   N={len(et_valid)} mean={et_valid.mean():.6f} median={np.median(et_valid):.6f} p90={np.percentile(et_valid, 90):.6f}")
    print(
        f"e_q [rad]: N={len(eq_arr)} mean={eq_arr.mean():.6f} median={np.median(eq_arr):.6f} p90={np.percentile(eq_arr, 90):.6f}")
    print(f"SLAB [-]:  N={len(slab_valid)} mean={slab_valid.mean():.6f} median={np.median(slab_valid):.6f} p90={np.percentile(slab_valid, 90):.6f}")
    print(f"RMSE [px]: N={len(rmse_arr)} mean={rmse_arr.mean():.2f} median={np.median(rmse_arr):.2f} p90={np.percentile(rmse_arr, 90):.2f}")

    if output_results:
        summary = {
            "total_images": int(len(annotations)),
            "missing_predictions": int(missing_pred),
            "skipped_few_keypoints": int(skipped_few_kpts),
            "failed_pnp": int(failed_pnp),
            "successful_evaluations": int(len(results)),

            "pnp_timing": {
                "frames": int(n_pnp),
                "total_s": float(total_pnp_time),
                "avg_ms": float(1000.0 * total_pnp_time / n_pnp) if n_pnp > 0 else None,
                "fps": float(n_pnp / total_pnp_time) if total_pnp_time > 0 else None,
            },

            "E_t_m": {
                "mean": float(np.mean(Et_arr)),
                "median": float(np.median(Et_arr)),
                "std": float(np.std(Et_arr)),
                "min": float(np.min(Et_arr)),
                "max": float(np.max(Et_arr)),
                "p90": float(np.percentile(Et_arr, 90)),
            },
            "e_t": {
                "mean": float(np.mean(et_valid)),
                "median": float(np.median(et_valid)),
                "std": float(np.std(et_valid)),
                "min": float(np.min(et_valid)),
                "max": float(np.max(et_valid)),
                "p90": float(np.percentile(et_valid, 90)),
            },
            "e_q_rad": {
                "mean": float(np.mean(eq_arr)),
                "median": float(np.median(eq_arr)),
                "std": float(np.std(eq_arr)),
                "min": float(np.min(eq_arr)),
                "max": float(np.max(eq_arr)),
                "p90": float(np.percentile(eq_arr, 90)),
            },
            "SLAB": {
                "mean": float(np.mean(slab_valid)),
                "median": float(np.median(slab_valid)),
                "std": float(np.std(slab_valid)),
                "min": float(np.min(slab_valid)),
                "max": float(np.max(slab_valid)),
                "p90": float(np.percentile(slab_valid, 90)),
            },
            "reprojection_rmse_px": {
                "mean": float(np.mean(rmse_arr)),
                "median": float(np.median(rmse_arr)),
                "p90": float(np.percentile(rmse_arr, 90)),
            },

            "detailed_results": results
        }

        with open(output_results, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"[OK] Risultati salvati in: {output_results}")


def main():
    parser = argparse.ArgumentParser(
        description="Valuta predizioni YOLO con PnP e calcola metriche SLAB (SPEED+)"
    )
    parser.add_argument("--camera", required=True, help="Path a camera.json")
    parser.add_argument("--ground_truth", required=True,
                        help="Path al JSON con ground truth (es. test.json)")
    parser.add_argument("--predictions", required=True,
                        help="Directory con file .txt delle predizioni YOLO")
    parser.add_argument("--output", default="results_speed_plus.json",
                        help="File JSON output con risultati dettagliati")

    parser.add_argument("--only_visible", action="store_true",
                        help="Usa solo keypoints con vis==2 (esclude occlusi vis==1)")
    parser.add_argument("--ransac", action="store_true",
                        help="Usa solvePnPRansac + refine su inliers (più robusto)")
    parser.add_argument("--ransac_err", type=float, default=8.0,
                        help="Reprojection error threshold per RANSAC (px)")
    parser.add_argument("--print_every", type=int, default=200,
                        help="Stampa progress ogni N immagini (0=off)")

    args = parser.parse_args()

    evaluate_predictions(
        args.camera,
        args.ground_truth,
        args.predictions,
        output_results=args.output,
        keep_occluded=(not args.only_visible),
        use_ransac=args.ransac,
        ransac_reproj_err=args.ransac_err,
        print_every=args.print_every
    )


if __name__ == "__main__":
    main()


# python pnp_eval_speedplus.py --camera ../dataset/speedplusv2/camera.json   --ground_truth ../dataset/speedplusv2/synthetic/validation.json   --predictions ../dataset/speedplus_yolo/predictions/test/   --output results_yolov11n.json
