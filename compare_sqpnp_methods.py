import matplotlib.pyplot as plt
import argparse
import json
from pathlib import Path

import numpy as np
import cv2
from scipy.spatial.transform import Rotation

# Matplotlib solo per salvare grafici (non serve display)
import matplotlib
matplotlib.use("Agg")


# =======================
#  TANGO GEOMETRY (11 keypoints)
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
    [0.3050, -0.5790, 0.2515],
], dtype=float)


# =======================
#  Utilities
# =======================
def load_camera(camera_json: str):
    with open(camera_json, "r") as f:
        cam = json.load(f)
    K = np.array(cam["cameraMatrix"], dtype=float)
    W = int(cam["Nu"])
    H = int(cam["Nv"])
    return K, W, H


def R_to_quat_wxyz(R):
    """Return quaternion [w, x, y, z] from rotation matrix."""
    rot = Rotation.from_matrix(R)
    q_xyzw = rot.as_quat()  # [x,y,z,w]
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)


def normalize_quat(q):
    q = np.asarray(q, dtype=float).reshape(-1)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / n


def quat_angle_error_rad(q_true, q_pred):
    """
    e_q = 2 * arccos(| q · q_hat |)   [rad]
    (abs per gestire q e -q equivalenti)
    """
    q_true = normalize_quat(q_true)
    q_pred = normalize_quat(q_pred)
    dot = float(np.dot(q_true, q_pred))
    dot = abs(dot)
    dot = np.clip(dot, -1.0, 1.0)
    return float(2.0 * np.arccos(dot))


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


def reprojection_rmse(R, t, pts3d, pts2d, K):
    """RMSE in pixel delle reproiezioni (diagnostico)."""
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
#  YOLO predictions loader (vis = 0/1/2)
# =======================
def load_yolo_predictions(txt_file, W, H, n_kpts=11, keep_occluded=True):
    """
    Supporta:
      - cls x y w h (kp_x kp_y kp_vis)*n
      - cls x y w h conf (kp_x kp_y kp_vis)*n
    Se multi-linea, prende la detection con conf più alta (se presente), altrimenti la prima.
    """
    txt_file = Path(txt_file)
    text = txt_file.read_text().strip()
    if not text:
        raise showerr(txt_file, "File vuoto")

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
            raise showerr(
                txt_file, f"Formato inatteso: len={L} (attesi {1+4+expect_kp} oppure {1+4+1+expect_kp})")

        if bbox_conf > best_conf:
            best_conf = bbox_conf
            best_parts = parts
            best_kp_start = kp_start

    kp_data = best_parts[best_kp_start:]

    keypoints_2d = np.zeros((n_kpts, 2), dtype=float)
    vis = np.zeros((n_kpts,), dtype=int)

    # Denormalizzazione coerente: x_norm * W, y_norm * H
    # (Se vuoi, puoi usare (W-1)/(H-1), ma la differenza è minima e qui restiamo consistenti.)
    for k in range(n_kpts):
        x_norm = float(kp_data[3*k + 0])
        y_norm = float(kp_data[3*k + 1])
        v = int(float(kp_data[3*k + 2]))  # 0/1/2

        u = x_norm * W
        vv = y_norm * H

        keypoints_2d[k] = [u, vv]
        vis[k] = v

    mask = (vis > 0) if keep_occluded else (vis == 2)
    return keypoints_2d, vis, mask


def showerr(path, msg):
    return ValueError(f"{msg} -> {path}")


# =======================
#  SQPNP solvers
# =======================
def solve_pnp_sqpnp(pts2d, pts3d, K):
    pts2d = np.asarray(pts2d, dtype=np.float32)
    pts3d = np.asarray(pts3d, dtype=np.float32)
    try:
        ok, rvec, tvec = cv2.solvePnP(
            pts3d, pts2d, K, None, flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error:
        return False, None, None
    if not ok:
        return False, None, None
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(-1).astype(float)
    return True, R.astype(float), t


def solve_pnp_sqpnp_ransac(pts2d, pts3d, K, reproj_err=8.0, iters=100, conf=0.99):
    pts2d = np.asarray(pts2d, dtype=np.float32)
    pts3d = np.asarray(pts3d, dtype=np.float32)

    # 1) RANSAC robusto: usa un solver stabile dentro RANSAC (EPNP)
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts3d, pts2d, K, None,
            reprojectionError=float(reproj_err),
            iterationsCount=int(iters),
            confidence=float(conf),
            flags=cv2.SOLVEPNP_EPNP
        )
    except cv2.error:
        return False, None, None, None

    if (not ok) or (inliers is None) or (len(inliers) < 4):
        return False, None, None, None

    inl = inliers.reshape(-1)

    # 2) Refine finale sugli inliers con SQPNP (quello che vuoi confrontare)
    ok2, R, t = solve_pnp_sqpnp(pts2d[inl], pts3d[inl], K)
    if not ok2:
        return False, None, None, None

    return True, R, t, inl


# =======================
#  Stats helpers
# =======================
def safe_stats(arr):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return {
        "N": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def make_cdf(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None, None
    v = np.sort(v)
    y = np.linspace(0, 1, v.size, endpoint=True)
    return v, y


# =======================
#  Main evaluation
# =======================
def evaluate(camera_json, ground_truth_json, predictions_dir, output_json,
             keep_occluded=True,
             ransac_reproj_err=8.0,
             ransac_iters=100,
             ransac_conf=0.99,
             print_every=200):

    K, W, H = load_camera(camera_json)

    with open(ground_truth_json, "r") as f:
        annotations = json.load(f)

    predictions_dir = Path(predictions_dir)
    output_json = Path(output_json)

    # plot dir: stessa cartella del json
    plot_dir = output_json.parent
    plot_dir.mkdir(parents=True, exist_ok=True)

    methods = ["SQPNP", "SQPNP_RANSAC"]
    per_method = {m: {
        "attempted": 0,
        "success": 0,
        "failed": 0,
        "missing_pred": 0,
        "skipped_few_kpts": 0,
        "Et": [], "et": [], "eq": [], "slab": [], "rmse": [],
        "results": []
    } for m in methods}

    print("\n" + "="*70)
    print("COMPARE PNP METHODS: SQPNP vs SQPNP+RANSAC")
    print("="*70)
    print(f"Camera:       {camera_json}")
    print(f"Ground truth:  {ground_truth_json}")
    print(f"Predictions:   {predictions_dir}")
    print(f"Images:        {len(annotations)}")
    print(f"keep_occluded: {keep_occluded} (vis>0 if True else vis==2)")
    print(f"Output JSON:   {output_json}")
    print(f"Plot dir:      {plot_dir}")
    print("="*70 + "\n")

    for idx, ann in enumerate(annotations):
        image_id = ann["filename"]
        stem = Path(image_id).stem
        pred_file = predictions_dir / f"{stem}.txt"

        q_true = np.array(ann["q_vbs2tango_true"], dtype=float)
        t_true = np.array(ann["r_Vo2To_vbs_true"], dtype=float)

        if not pred_file.exists():
            for m in methods:
                per_method[m]["missing_pred"] += 1
            continue

        try:
            keypoints_2d, vis, mask = load_yolo_predictions(
                pred_file, W, H, n_kpts=len(tango_keypoints), keep_occluded=keep_occluded
            )
        except Exception as e:
            # Se parsing fallisce, conta come failed per entrambi (stesso input)
            for m in methods:
                per_method[m]["failed"] += 1
            continue

        if int(mask.sum()) < 4:
            for m in methods:
                per_method[m]["skipped_few_kpts"] += 1
            continue

        pts2d = keypoints_2d[mask]
        pts3d = tango_keypoints[mask]

        # -------- SQPNP (no RANSAC) --------
        per_method["SQPNP"]["attempted"] += 1
        ok, R, t = solve_pnp_sqpnp(pts2d, pts3d, K)
        if ok:
            per_method["SQPNP"]["success"] += 1
            q_pred = R_to_quat_wxyz(R)

            E_t, e_t, e_q, slab_i = compute_slab_metrics(
                q_true, t_true, q_pred, t)
            rmse_px = reprojection_rmse(R, t, pts3d, pts2d, K)

            per_method["SQPNP"]["Et"].append(E_t)
            per_method["SQPNP"]["et"].append(e_t)
            per_method["SQPNP"]["eq"].append(e_q)
            per_method["SQPNP"]["slab"].append(slab_i)
            per_method["SQPNP"]["rmse"].append(rmse_px)

            per_method["SQPNP"]["results"].append({
                "filename": image_id,
                "num_keypoints_used": int(mask.sum()),
                "E_t_m": float(E_t),
                "e_t": float(e_t) if np.isfinite(e_t) else None,
                "e_q_rad": float(e_q),
                "SLAB_i": float(slab_i) if np.isfinite(slab_i) else None,
                "reprojection_rmse_px": float(rmse_px),
                "q_true": q_true.tolist(),
                "t_true": t_true.tolist(),
                "q_pred": q_pred.tolist(),
                "t_pred": np.asarray(t, dtype=float).reshape(3).tolist(),
            })
        else:
            per_method["SQPNP"]["failed"] += 1

        # -------- SQPNP + RANSAC --------
        per_method["SQPNP_RANSAC"]["attempted"] += 1
        ok, R, t, inl = solve_pnp_sqpnp_ransac(
            pts2d, pts3d, K,
            reproj_err=ransac_reproj_err,
            iters=ransac_iters,
            conf=ransac_conf
        )
        if ok:
            per_method["SQPNP_RANSAC"]["success"] += 1
            q_pred = R_to_quat_wxyz(R)

            used2d = pts2d[inl]
            used3d = pts3d[inl]

            E_t, e_t, e_q, slab_i = compute_slab_metrics(
                q_true, t_true, q_pred, t)
            rmse_px = reprojection_rmse(R, t, used3d, used2d, K)

            per_method["SQPNP_RANSAC"]["Et"].append(E_t)
            per_method["SQPNP_RANSAC"]["et"].append(e_t)
            per_method["SQPNP_RANSAC"]["eq"].append(e_q)
            per_method["SQPNP_RANSAC"]["slab"].append(slab_i)
            per_method["SQPNP_RANSAC"]["rmse"].append(rmse_px)

            per_method["SQPNP_RANSAC"]["results"].append({
                "filename": image_id,
                "num_keypoints_used": int(len(inl)),
                "E_t_m": float(E_t),
                "e_t": float(e_t) if np.isfinite(e_t) else None,
                "e_q_rad": float(e_q),
                "SLAB_i": float(slab_i) if np.isfinite(slab_i) else None,
                "reprojection_rmse_px": float(rmse_px),
                "q_true": q_true.tolist(),
                "t_true": t_true.tolist(),
                "q_pred": q_pred.tolist(),
                "t_pred": np.asarray(t, dtype=float).reshape(3).tolist(),
                "ransac_inliers": int(len(inl)),
            })
        else:
            per_method["SQPNP_RANSAC"]["failed"] += 1

        if print_every and (idx + 1) % int(print_every) == 0:
            print(f"[{idx+1}/{len(annotations)}] progress...")

    # =======================
    #  Print summary to bash
    # =======================
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)

    summary = {
        "camera": str(camera_json),
        "ground_truth": str(ground_truth_json),
        "predictions": str(predictions_dir),
        "total_images": int(len(annotations)),
        "keep_occluded": bool(keep_occluded),
        "methods": {}
    }

    for m in methods:
        attempted = per_method[m]["attempted"]
        failed = per_method[m]["failed"]
        success = per_method[m]["success"]
        miss = per_method[m]["missing_pred"]
        skip = per_method[m]["skipped_few_kpts"]

        fail_rate = (failed / attempted) if attempted > 0 else np.nan

        Et_stats = safe_stats(per_method[m]["Et"])
        et_stats = safe_stats(per_method[m]["et"])
        eq_stats = safe_stats(per_method[m]["eq"])
        slab_stats = safe_stats(per_method[m]["slab"])
        rmse_stats = safe_stats(per_method[m]["rmse"])

        print(f"\n--- {m} ---")
        print(
            f"attempted: {attempted} | success: {success} | failed: {failed} | failure_rate: {fail_rate:.6f}")
        print(f"missing_pred: {miss} | skipped_few_kpts: {skip}")

        def pstats(name, st, unit=""):
            if st is None:
                print(f"{name}: N=0")
                return
            print(
                f"{name} {unit} : N={st['N']} mean={st['mean']:.6f} median={st['median']:.6f} p90={st['p90']:.6f}")

        pstats("E_t", Et_stats, "[m]")
        pstats("e_t", et_stats, "[-]")
        pstats("e_q", eq_stats, "[rad]")
        pstats("SLAB", slab_stats, "[-]")
        if rmse_stats is not None:
            print(
                f"RMSE [px]: N={rmse_stats['N']} mean={rmse_stats['mean']:.2f} median={rmse_stats['median']:.2f} p90={rmse_stats['p90']:.2f}")

        summary["methods"][m] = {
            "attempted": int(attempted),
            "success": int(success),
            "failed": int(failed),
            "failure_rate": float(fail_rate) if np.isfinite(fail_rate) else None,
            "missing_predictions": int(miss),
            "skipped_few_keypoints": int(skip),
            "E_t_m": Et_stats,
            "e_t": et_stats,
            "e_q_rad": eq_stats,
            "SLAB": slab_stats,
            "reprojection_rmse_px": rmse_stats,
            "detailed_results": per_method[m]["results"],
        }

    # =======================
    #  Save JSON
    # =======================
    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[OK] Saved JSON: {output_json}")

    # =======================
    #  Plots
    # =======================
    save_plots(per_method, methods, plot_dir)
    print(f"[OK] Saved plots into: {plot_dir}")
    print("="*70 + "\n")


def save_plots(per_method, methods, plot_dir: Path):
    plot_dir = Path(plot_dir)

    # Failure rate bar
    labels = methods
    fr = []
    for m in methods:
        a = per_method[m]["attempted"]
        f = per_method[m]["failed"]
        fr.append((f / a) if a > 0 else np.nan)

    plt.figure()
    plt.bar(labels, fr)
    plt.title("PnP failure rate (failed / attempted)")
    plt.ylabel("Failure rate")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(plot_dir / "bar_failrate.png", dpi=150)
    plt.close()

    # Boxplots (no fliers) for e_q and SLAB
    def boxplot_metric(metric_key, title, ylabel, fname):
        data = []
        for m in methods:
            arr = np.asarray(per_method[m][metric_key], dtype=float)
            arr = arr[np.isfinite(arr)]
            data.append(arr)
        plt.figure()
        plt.boxplot(data, labels=methods, showfliers=False)
        plt.title(title)
        plt.ylabel(ylabel)
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(plot_dir / fname, dpi=150)
        plt.close()

    boxplot_metric("eq", "Rotation error e_q (boxplot, no outliers)",
                   "e_q [rad]", "boxplot_e_q_rad.png")
    boxplot_metric("slab", "SLAB distribution (boxplot, no outliers)",
                   "SLAB [-]", "boxplot_SLAB.png")

    # CDF plots
    def cdf_plot(metric_key, title, xlabel, fname):
        plt.figure()
        for m in methods:
            x, y = make_cdf(per_method[m][metric_key])
            if x is None:
                continue
            plt.plot(x, y, label=m)
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel("CDF")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_dir / fname, dpi=150)
        plt.close()

    cdf_plot("eq", "Rotation error e_q CDF", "e_q [rad]", "cdf_e_q_rad.png")
    cdf_plot("Et", "Translation error E_t CDF", "E_t [m]", "cdf_E_t_m.png")
    cdf_plot("slab", "SLAB CDF", "SLAB [-]", "cdf_SLAB.png")


# =======================
#  CLI
# =======================
def main():
    parser = argparse.ArgumentParser(
        description="Compare SQPNP vs SQPNP+RANSAC on SPEED+ metrics (E_t, e_t, e_q, SLAB) + reprojection RMSE"
    )
    parser.add_argument("--camera", required=True, help="Path to camera.json")
    parser.add_argument("--ground_truth", required=True,
                        help="Path to ground truth JSON (e.g., test.json)")
    parser.add_argument("--predictions", required=True,
                        help="Directory with YOLO prediction .txt files")
    parser.add_argument("--output", required=True,
                        help="Output JSON file path (e.g., results/compare_sqpnp.json)")

    parser.add_argument("--only_visible", action="store_true",
                        help="Use only keypoints with vis==2 (exclude occluded vis==1)")
    parser.add_argument("--ransac_err", type=float, default=8.0,
                        help="RANSAC reprojection threshold [px]")
    parser.add_argument("--ransac_iters", type=int, default=100,
                        help="RANSAC iterations")
    parser.add_argument("--ransac_conf", type=float, default=0.99,
                        help="RANSAC confidence")
    parser.add_argument("--print_every", type=int, default=200,
                        help="Print progress every N images (0=off)")

    args = parser.parse_args()

    out = Path(args.output)
    # Se l'utente passa una directory per sbaglio, salva dentro results.json
    if out.exists() and out.is_dir():
        out = out / "compare_sqpnp.json"
    elif str(args.output).endswith("/") or str(args.output).endswith("\\"):
        out = Path(args.output) / "compare_sqpnp.json"

    evaluate(
        camera_json=args.camera,
        ground_truth_json=args.ground_truth,
        predictions_dir=args.predictions,
        output_json=out,
        keep_occluded=(not args.only_visible),
        ransac_reproj_err=args.ransac_err,
        ransac_iters=args.ransac_iters,
        ransac_conf=args.ransac_conf,
        print_every=args.print_every
    )


if __name__ == "__main__":
    main()
