import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation


# ============================================================
# SPEED+ TANGO GEOMETRY (11 keypoints)
# ============================================================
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
], dtype=np.float64)


# ============================================================
# CAMERA / DATA LOADING
# ============================================================
def load_camera(camera_json):
    with open(camera_json, "r") as f:
        cam = json.load(f)
    K = np.array(cam["cameraMatrix"], dtype=np.float64)
    W = int(cam["Nu"])
    H = int(cam["Nv"])
    dist = None
    if "distCoeffs" in cam:
        dist = np.array(cam["distCoeffs"], dtype=np.float64).reshape(-1, 1)
    return K, dist, W, H


def load_yolo_predictions(txt_file, W, H, n_kpts=11):
    parts = Path(txt_file).read_text().strip().split()
    if len(parts) < 5 + 3 * n_kpts:
        raise ValueError(f"Malformed YOLO label: {txt_file}")
    kp = parts[5:]

    keypoints_2d = np.zeros((n_kpts, 2), dtype=np.float64)
    vis = np.zeros(n_kpts, dtype=np.int32)

    for i in range(n_kpts):
        x = float(kp[3 * i + 0])
        y = float(kp[3 * i + 1])
        v = int(float(kp[3 * i + 2]))
        keypoints_2d[i] = [x * (W - 1), y * (H - 1)]
        vis[i] = v

    mask = vis > 0
    return keypoints_2d, vis, mask


# ============================================================
# MATH UTILS
# ============================================================
def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([1, 0, 0, 0], dtype=np.float64)


def R_to_quat_wxyz(R):
    q = Rotation.from_matrix(R).as_quat()  # [x,y,z,w]
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)  # [w,x,y,z]


def quat_angle_error_rad(q_true, q_pred):
    q_true = normalize_quat(q_true)
    q_pred = normalize_quat(q_pred)
    dot = abs(np.dot(q_true, q_pred))
    dot = np.clip(dot, -1.0, 1.0)
    return float(2.0 * np.arccos(dot))


def reprojection_rmse(R, t, pts3d, pts2d, K, dist=None):
    rvec, _ = cv2.Rodrigues(R.astype(np.float64))
    proj, _ = cv2.projectPoints(
        pts3d.astype(np.float64),
        rvec.astype(np.float64),
        t.reshape(3, 1).astype(np.float64),
        K.astype(np.float64),
        dist
    )
    proj = proj.reshape(-1, 2)
    err = proj - pts2d
    return float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))


def compute_slab(q_true, t_true, q_pred, t_pred):
    E_t = float(np.linalg.norm(t_true - t_pred))
    denom = float(np.linalg.norm(t_true))
    e_t = float(E_t / denom) if denom > 1e-12 else np.nan
    e_q = float(quat_angle_error_rad(q_true, q_pred))
    slab = float(e_t + e_q) if np.isfinite(e_t) else np.nan
    return E_t, e_t, e_q, slab


def safe_percentile(x, p):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.percentile(x, p))


def safe_mean(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.mean(x))


def to_float_or_nan(x):
    try:
        if x is None:
            return np.nan
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def is_degenerate_2d(points2d, min_spread_px=1.0):
    P = np.asarray(points2d, dtype=np.float64)
    if P.shape[0] < 4:
        return True

    dx = float(P[:, 0].max() - P[:, 0].min())
    dy = float(P[:, 1].max() - P[:, 1].min())
    if dx < min_spread_px and dy < min_spread_px:
        return True

    vx = float(np.var(P[:, 0]))
    vy = float(np.var(P[:, 1]))
    if (vx + vy) < 1e-6:
        return True

    return False


# ============================================================
# PNP SOLVERS
# ============================================================
P3P_FLAGS = {cv2.SOLVEPNP_P3P, cv2.SOLVEPNP_AP3P}


def pick_topk_by_visibility(pts2d, pts3d, vis, k=4):
    idx = np.argsort(-vis)[:k]
    return pts2d[idx], pts3d[idx], vis[idx]


def solve_pnp_generic(pts2d, pts3d, K, dist, flag, vis=None):
    """
    Unified wrapper around solvePnP / solvePnPGeneric (for P3P/AP3P).
    Robust to OpenCV exceptions (e.g., SQPNP degeneracy assertions).
    """
    pts2d = np.asarray(pts2d, dtype=np.float64)
    pts3d = np.asarray(pts3d, dtype=np.float64)

    if pts2d.shape[0] < 4:
        return False, None, None, np.nan, "too_few_points"

    # P3P/AP3P: need exactly 4 correspondences -> use top-4 by visibility
    if flag in P3P_FLAGS:
        if vis is None:
            vis = np.ones((pts2d.shape[0],), dtype=np.int32)

        pts2d4, pts3d4, _ = pick_topk_by_visibility(pts2d, pts3d, vis, k=4)

        try:
            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                pts3d4, pts2d4, K, dist, flags=flag
            )
        except cv2.error as e:
            return False, None, None, np.nan, f"opencv_error:{str(e).splitlines()[-1]}"

        if (not ok) or (rvecs is None) or (tvecs is None) or (len(rvecs) == 0):
            return False, None, None, np.nan, "no_solution"

        best_rmse = np.inf
        best_R, best_t = None, None
        for rvec, tvec in zip(rvecs, tvecs):
            R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
            t = np.asarray(tvec, dtype=np.float64).reshape(3)
            rmse = reprojection_rmse(R, t, pts3d4, pts2d4, K, dist)
            if rmse < best_rmse:
                best_rmse = rmse
                best_R, best_t = R, t

        return True, best_R, best_t, float(best_rmse), "ok"

    # General case
    try:
        ok, rvec, tvec = cv2.solvePnP(pts3d, pts2d, K, dist, flags=int(flag))
    except cv2.error as e:
        return False, None, None, np.nan, f"opencv_error:{str(e).splitlines()[-1]}"

    if not ok:
        return False, None, None, np.nan, "no_solution"

    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    t = np.asarray(tvec, dtype=np.float64).reshape(3)
    rmse = reprojection_rmse(R, t, pts3d, pts2d, K, dist)
    return True, R, t, float(rmse), "ok"


def refine_iterative(R_init, t_init, pts2d, pts3d, K, dist):
    """
    Levenberg-Marquardt refinement (ITERATIVE) with extrinsic guess.
    """
    rvec_init, _ = cv2.Rodrigues(R_init.astype(np.float64))
    tvec_init = t_init.reshape(3, 1).astype(np.float64)

    try:
        ok, rvec, tvec = cv2.solvePnP(
            pts3d.astype(np.float64),
            pts2d.astype(np.float64),
            K.astype(np.float64),
            dist,
            rvec=rvec_init,
            tvec=tvec_init,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
    except cv2.error:
        return False, None, None

    if not ok:
        return False, None, None

    R, _ = cv2.Rodrigues(rvec)
    return True, R, tvec.reshape(3)


def ransac_inlier_mask_common(pts2d, pts3d, K, dist,
                              reproj_error=8.0, confidence=0.99, iterations=200,
                              ransac_flag=cv2.SOLVEPNP_EPNP):
    """
    Compute a common inlier mask using solvePnPRansac with a fixed backend (default EPnP).
    This mask is then used for all solvers to ensure a fair comparison.
    """
    pts2d = np.asarray(pts2d, dtype=np.float64)
    pts3d = np.asarray(pts3d, dtype=np.float64)

    if pts2d.shape[0] < 4:
        return None

    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts3d, pts2d, K, dist,
            iterationsCount=int(iterations),
            reprojectionError=float(reproj_error),
            confidence=float(confidence),
            flags=int(ransac_flag)
        )
    except cv2.error:
        return None

    if (not ok) or (inliers is None) or (len(inliers) == 0):
        return None

    mask = np.zeros((pts2d.shape[0],), dtype=bool)
    mask[inliers.reshape(-1)] = True
    return mask


# ============================================================
# PLOTTING
# ============================================================
def plot_multi_dataset_comparison(outdir, all_results, datasets, metric, ylabel, title):
    methods = sorted(all_results[datasets[0]].keys())

    fig, ax = plt.subplots(figsize=(14, 6))
    x_pos = np.arange(len(methods))
    width = 0.25

    # keep fixed colors (ok for thesis figures); remove if you prefer defaults
    colors = ['#3498db', '#e74c3c', '#2ecc71']

    for i, dataset in enumerate(datasets):
        data = []
        for method in methods:
            vals = [to_float_or_nan(r.get(metric, np.nan))
                    for r in all_results[dataset][method]]
            vals = [v for v in vals if np.isfinite(v)]
            data.append(vals)

        positions = x_pos + (i - 1) * width
        bp = ax.boxplot(
            data,
            positions=positions,
            widths=width * 0.8,
            patch_artist=True,
            showfliers=False,
            boxprops=dict(facecolor=colors[i % len(colors)], alpha=0.7),
            medianprops=dict(color='black', linewidth=2)
        )
        bp['boxes'][0].set_label(dataset)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(outdir / f"multi_{metric}.png", dpi=200)
    plt.close()


def plot_cdf_comparison(outdir, all_results, datasets, metric, xlabel, title):
    methods = sorted(all_results[datasets[0]].keys())

    fig, axes = plt.subplots(1, len(datasets), figsize=(18, 5))
    if len(datasets) == 1:
        axes = [axes]

    colors = plt.cm.tab10(np.linspace(0, 1, len(methods)))

    for idx, dataset in enumerate(datasets):
        ax = axes[idx]
        for i, method in enumerate(methods):
            vals = [to_float_or_nan(r.get(metric, np.nan))
                    for r in all_results[dataset][method]]
            vals = np.array(
                [v for v in vals if np.isfinite(v)], dtype=np.float64)
            if vals.size > 0:
                x = np.sort(vals)
                y = np.linspace(0, 1, len(x))
                ax.plot(x, y, label=method, color=colors[i], linewidth=2)

        ax.set_title(f"{dataset}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("CDF")
        ax.grid(True, alpha=0.3)
        if idx == len(datasets) - 1:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(outdir / f"cdf_{metric}_all.png", dpi=200, bbox_inches='tight')
    plt.close()


def plot_pareto_multi(outdir, all_summaries, datasets):
    """
    Pareto plot uses MEAN values:
      x = mean SLAB
      y = failure rate (attempted)
      color/size = mean runtime (ms)
    """
    fig, axes = plt.subplots(1, len(datasets), figsize=(18, 5))
    if len(datasets) == 1:
        axes = [axes]

    for idx, dataset in enumerate(datasets):
        ax = axes[idx]
        summary = all_summaries[dataset]

        xs, ys, ts, names = [], [], [], []
        for r in summary:
            mS = to_float_or_nan(r.get("mean_SLAB", np.nan))
            if np.isfinite(mS):
                xs.append(mS)
                ys.append(to_float_or_nan(r.get("fail_rate_attempted", 0.0)))
                ts.append(to_float_or_nan(r.get("mean_ms", 0.0)))
                names.append(r["method"])

        if len(xs) > 0:
            xs, ys, ts = np.array(xs), np.array(ys), np.array(ts)
            t_norm = (ts - np.nanmin(ts)) / \
                (np.nanmax(ts) - np.nanmin(ts) + 1e-12)
            sizes = 100 + 400 * t_norm

            sc = ax.scatter(xs, ys, s=sizes, c=ts, cmap='viridis',
                            alpha=0.7, edgecolors='black')
            for x, y, n in zip(xs, ys, names):
                ax.annotate(n, (x, y), textcoords="offset points",
                            xytext=(5, 5), fontsize=8, alpha=0.8)

            if idx == len(datasets) - 1:
                plt.colorbar(sc, ax=ax, label="mean time [ms]")

        ax.set_title(f"{dataset}")
        ax.set_xlabel("mean SLAB (lower better)")
        ax.set_ylabel("failure rate (lower better)")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Pareto: Accuracy vs Robustness vs Speed",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(outdir / "pareto_multi.png", dpi=200, bbox_inches='tight')
    plt.close()


def plot_heatmap_comparison(outdir, all_summaries, datasets, metric, title):
    methods = sorted({r["method"] for r in all_summaries[datasets[0]]})
    matrix = np.zeros((len(methods), len(datasets)), dtype=np.float64)
    matrix[:] = np.nan

    for j, dataset in enumerate(datasets):
        method_dict = {r["method"]: to_float_or_nan(r.get(metric, np.nan))
                       for r in all_summaries[dataset]}
        for i, method in enumerate(methods):
            matrix[i, j] = method_dict.get(method, np.nan)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, aspect='auto', cmap='RdYlGn_r',
                   interpolation='nearest')

    ax.set_xticks(np.arange(len(datasets)))
    ax.set_yticks(np.arange(len(methods)))
    ax.set_xticklabels(datasets)
    ax.set_yticklabels(methods)

    for i in range(len(methods)):
        for j in range(len(datasets)):
            val = matrix[i, j]
            ax.text(j, i, f"{val:.3f}" if np.isfinite(val) else "N/A",
                    ha="center", va="center", color="black", fontsize=9)

    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(outdir / f"heatmap_{metric}.png", dpi=200)
    plt.close()


def plot_ranking_table(outdir, all_summaries, datasets):
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('tight')
    ax.axis('off')

    metrics = ["median_SLAB", "fail_rate_attempted", "median_ms"]
    metric_names = ["SLAB↓", "Fail Rate↓", "Time↓"]

    table_data = [["Method"] +
                  [f"{ds}\n{mn}" for ds in datasets for mn in metric_names]]
    methods = sorted({r["method"] for r in all_summaries[datasets[0]]})

    for method in methods:
        row = [method]
        for dataset in datasets:
            method_dict = {r["method"]: r for r in all_summaries[dataset]}
            r = method_dict.get(method, {})
            for metric in metrics:
                val = to_float_or_nan(r.get(metric, np.nan))
                row.append(f"{val:.4f}" if np.isfinite(val) else "N/A")
        table_data.append(row)

    table = ax.table(
        cellText=table_data,
        cellLoc='center',
        loc='center',
        colWidths=[0.15] + [0.08] * (len(datasets) * len(metrics))
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 2)

    for i in range(len(table_data[0])):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(weight='bold', color='white')

    plt.title("Performance Ranking Across Datasets", fontsize=14, pad=20)
    plt.savefig(outdir / "ranking_table.png", dpi=200, bbox_inches='tight')
    plt.close()


# ============================================================
# PROCESS SINGLE DATASET
# ============================================================
def process_dataset(camera_file, gt_file, pred_dir, args):
    K, dist, W, H = load_camera(camera_file)

    with open(gt_file, "r") as f:
        annotations = json.load(f)

    # NOTE: IPPE and IPPE_SQUARE REMOVED
    methods = {
        "ITERATIVE": cv2.SOLVEPNP_ITERATIVE,
        "P3P": cv2.SOLVEPNP_P3P,
        "AP3P": cv2.SOLVEPNP_AP3P,
        "EPNP": cv2.SOLVEPNP_EPNP,
        "DLS": cv2.SOLVEPNP_DLS,      # OpenCV falls back to EPnP
        "UPNP": cv2.SOLVEPNP_UPNP,    # OpenCV falls back to EPnP
        "SQPNP": cv2.SOLVEPNP_SQPNP,
    }

    results = {m: [] for m in methods}
    timing = {m: {"attempted_ms": [], "success_ms": []} for m in methods}
    counts = {m: {"attempted": 0, "ok": 0, "fail": 0,
                  "missing": 0, "few_pts": 0, "skipped": 0} for m in methods}

    for i, ann in enumerate(annotations):
        name = Path(ann["filename"]).stem
        pred_file = Path(pred_dir) / f"{name}.txt"

        if not pred_file.exists():
            for m in methods:
                counts[m]["missing"] += 1
            continue

        q_true = np.array(ann["q_vbs2tango_true"], dtype=np.float64)
        t_true = np.array(ann["r_Vo2To_vbs_true"], dtype=np.float64)

        try:
            kpts2d, vis, mask = load_yolo_predictions(
                pred_file, W, H, n_kpts=11)
        except Exception:
            for m in methods:
                counts[m]["missing"] += 1
            continue

        if int(mask.sum()) < 4:
            for m in methods:
                counts[m]["few_pts"] += 1
            continue

        pts2d_all = kpts2d[mask]
        pts3d_all = tango_keypoints[mask]
        vis_all = vis[mask]

        # ---- common inliers once per image (EPnP-RANSAC) ----
        common_inliers = None
        if args.use_ransac:
            common_inliers = ransac_inlier_mask_common(
                pts2d_all, pts3d_all, K, dist,
                reproj_error=args.ransac_err,
                confidence=args.ransac_conf,
                iterations=args.ransac_iters,
                ransac_flag=cv2.SOLVEPNP_EPNP
            )

        for mname, flag in methods.items():
            counts[mname]["attempted"] += 1
            t0 = time.perf_counter()

            ok, R, tvec, rmse = False, None, None, np.nan

            if args.use_ransac:
                # need valid common inliers
                if (common_inliers is None) or (int(common_inliers.sum()) < args.min_inliers):
                    dt_ms = 1000.0 * (time.perf_counter() - t0)
                    timing[mname]["attempted_ms"].append(dt_ms)
                    counts[mname]["fail"] += 1
                    continue

                pts2d_use = pts2d_all[common_inliers]
                pts3d_use = pts3d_all[common_inliers]
                vis_use = vis_all[common_inliers]

                # avoid SQPNP assertion on degenerate sets
                if mname == "SQPNP" and is_degenerate_2d(pts2d_use, min_spread_px=args.degen_min_spread_px):
                    dt_ms = 1000.0 * (time.perf_counter() - t0)
                    timing[mname]["attempted_ms"].append(dt_ms)
                    counts[mname]["fail"] += 1
                    continue

                ok, R, tvec, rmse, _ = solve_pnp_generic(
                    pts2d_use, pts3d_use, K, dist, flag, vis=vis_use
                )

                if ok and args.refine and (pts2d_use.shape[0] >= args.refine_min_pts):
                    ok_ref, Rr, tr = refine_iterative(
                        R, tvec, pts2d_use, pts3d_use, K, dist)
                    if ok_ref:
                        R, tvec = Rr, tr
                        rmse = reprojection_rmse(
                            R, tvec, pts3d_use, pts2d_use, K, dist)

            else:
                # no RANSAC: use all visible points
                if mname == "SQPNP" and is_degenerate_2d(pts2d_all, min_spread_px=args.degen_min_spread_px):
                    dt_ms = 1000.0 * (time.perf_counter() - t0)
                    timing[mname]["attempted_ms"].append(dt_ms)
                    counts[mname]["fail"] += 1
                    continue

                ok, R, tvec, rmse, _ = solve_pnp_generic(
                    pts2d_all, pts3d_all, K, dist, flag, vis=vis_all
                )

                if ok and args.refine and (pts2d_all.shape[0] >= args.refine_min_pts):
                    ok_ref, Rr, tr = refine_iterative(
                        R, tvec, pts2d_all, pts3d_all, K, dist)
                    if ok_ref:
                        R, tvec = Rr, tr
                        rmse = reprojection_rmse(
                            R, tvec, pts3d_all, pts2d_all, K, dist)

            dt_ms = 1000.0 * (time.perf_counter() - t0)
            timing[mname]["attempted_ms"].append(dt_ms)

            if not ok:
                counts[mname]["fail"] += 1
                continue

            counts[mname]["ok"] += 1
            timing[mname]["success_ms"].append(dt_ms)

            q_pred = R_to_quat_wxyz(R)
            E_t, e_t, e_q, slab = compute_slab(q_true, t_true, q_pred, tvec)

            results[mname].append({
                "img": name,
                "E_t": E_t,
                "e_t": e_t,
                "e_q": e_q,
                "SLAB": slab,
                "rmse_px": float(rmse),
                "n_pts": int(pts2d_all.shape[0]),
                "n_inliers": int(common_inliers.sum()) if (args.use_ransac and common_inliers is not None) else None,
            })

        if args.print_every > 0 and (i + 1) % args.print_every == 0:
            print(f"  [{i+1}/{len(annotations)}] processed")

    # Summary
    summary = []
    for m in methods.keys():
        attempted = counts[m]["attempted"]
        fail = counts[m]["fail"]
        ok_n = counts[m]["ok"]
        fail_rate = (fail / attempted) if attempted > 0 else np.nan

        slab_vals = [r["SLAB"] for r in results[m]]
        eq_vals = [r["e_q"] for r in results[m]]
        Et_vals = [r["E_t"] for r in results[m]]
        rmse_vals = [r["rmse_px"] for r in results[m]]

        summary.append({
            "method": m,
            "ok": ok_n,
            "attempted": attempted,
            "fail": fail,
            "fail_rate_attempted": float(fail_rate) if np.isfinite(fail_rate) else None,

            # --- MEANS (used in Pareto) ---
            "mean_SLAB": safe_mean(slab_vals),
            "mean_e_q_rad": safe_mean(eq_vals),
            "mean_E_t_m": safe_mean(Et_vals),
            "mean_rmse_px": safe_mean(rmse_vals),
            "mean_ms": safe_mean(timing[m]["success_ms"]),

            # --- MEDIANS / P90 (keep for other plots) ---
            "median_SLAB": safe_percentile(slab_vals, 50),
            "p90_SLAB": safe_percentile(slab_vals, 90),
            "median_e_q_rad": safe_percentile(eq_vals, 50),
            "p90_e_q_rad": safe_percentile(eq_vals, 90),
            "median_E_t_m": safe_percentile(Et_vals, 50),
            "p90_E_t_m": safe_percentile(Et_vals, 90),
            "median_rmse_px": safe_percentile(rmse_vals, 50),
            "p90_rmse_px": safe_percentile(rmse_vals, 90),
            "median_ms": safe_percentile(timing[m]["success_ms"], 50),
            "p90_ms": safe_percentile(timing[m]["success_ms"], 90),
        })

    return results, summary, counts


# ============================================================
# MAIN
# ============================================================
def main():
    ap = argparse.ArgumentParser(
        description="Multi-dataset PnP solver comparison for SPEED+ (robust + fair)")

    ap.add_argument("--datasets", nargs="+", required=True,
                    help="Dataset labels (e.g., synthetic lightbox sunlamp). Used only for naming outputs.")
    ap.add_argument("--cameras", nargs="+", required=True,
                    help="Camera JSON (repeat one per dataset).")
    ap.add_argument("--ground_truths", nargs="+", required=True,
                    help="Ground-truth JSON files (one per dataset).")
    ap.add_argument("--predictions", nargs="+", required=True,
                    help="Prediction folders (one per dataset).")

    ap.add_argument("--output_dir", default="pnp_multi_compare")

    ap.add_argument("--use_ransac", action="store_true",
                    help="If set, compute a common inlier set via EPnP-RANSAC and run all solvers on those inliers.")
    ap.add_argument("--ransac_err", type=float, default=8.0)
    ap.add_argument("--ransac_conf", type=float, default=0.99)
    ap.add_argument("--ransac_iters", type=int, default=200)
    ap.add_argument("--min_inliers", type=int, default=6)

    ap.add_argument("--refine", action="store_true",
                    help="If set, refine with ITERATIVE (LM) after the initial solver.")
    ap.add_argument("--refine_min_pts", type=int, default=6)

    ap.add_argument("--degen_min_spread_px", type=float, default=1.0,
                    help="Min spread in px to consider 2D points non-degenerate (helps avoid SQPnP assertions).")
    ap.add_argument("--print_every", type=int, default=500)
    args = ap.parse_args()

    n = len(args.datasets)
    if len(args.cameras) != n:
        raise ValueError(
            f"Number of cameras ({len(args.cameras)}) must match datasets ({n})")
    if len(args.ground_truths) != n:
        raise ValueError(
            f"Number of ground_truths ({len(args.ground_truths)}) must match datasets ({n})")
    if len(args.predictions) != n:
        raise ValueError(
            f"Number of predictions ({len(args.predictions)}) must match datasets ({n})")

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    all_summaries = {}
    all_counts = {}

    print("\n" + "=" * 80)
    print("MULTI-DATASET PnP SOLVER COMPARISON")
    print("=" * 80)
    print(f"Datasets: {args.datasets}")
    print(f"Mode    : {'RANSAC (common inliers)' if args.use_ransac else 'No-RANSAC'}"
          f"{' + refine' if args.refine else ''}")
    print(f"Output  : {outdir.resolve()}\n")

    for ds_name, cam_file, gt_file, pred_dir in zip(args.datasets, args.cameras, args.ground_truths, args.predictions):
        print(f"\n[DATASET] {ds_name}")
        print(f"  camera      : {cam_file}")
        print(f"  ground truth: {gt_file}")
        print(f"  predictions : {pred_dir}\n")

        ds_results, ds_summary, ds_counts = process_dataset(
            cam_file, gt_file, pred_dir, args)

        all_results[ds_name] = ds_results
        all_summaries[ds_name] = ds_summary
        all_counts[ds_name] = ds_counts

        ds_dir = outdir / ds_name
        ds_dir.mkdir(parents=True, exist_ok=True)

        with open(ds_dir / "results_per_image.json", "w") as f:
            json.dump(ds_results, f, indent=2)
        with open(ds_dir / "summary.json", "w") as f:
            json.dump(ds_summary, f, indent=2)

        # include mean_* in CSV too (useful for Pareto inspection)
        csv_lines = [
            "method,ok,attempted,fail,fail_rate,"
            "mean_SLAB,mean_e_q_rad,mean_E_t_m,mean_rmse_px,mean_ms,"
            "median_SLAB,p90_SLAB,median_e_q_rad,p90_e_q_rad,median_E_t_m,p90_E_t_m,median_rmse_px,p90_rmse_px,median_ms,p90_ms,"
            "missing,few_pts,skipped"
        ]
        for r in ds_summary:
            m = r["method"]
            c = ds_counts[m]
            csv_lines.append(
                f"{m},{r['ok']},{r['attempted']},{r['fail']},{r['fail_rate_attempted']},"
                f"{r['mean_SLAB']},{r['mean_e_q_rad']},{r['mean_E_t_m']},{r['mean_rmse_px']},{r['mean_ms']},"
                f"{r['median_SLAB']},{r['p90_SLAB']},"
                f"{r['median_e_q_rad']},{r['p90_e_q_rad']},"
                f"{r['median_E_t_m']},{r['p90_E_t_m']},"
                f"{r['median_rmse_px']},{r['p90_rmse_px']},"
                f"{r['median_ms']},{r['p90_ms']},"
                f"{c['missing']},{c['few_pts']},{c['skipped']}"
            )
        (ds_dir / "summary.csv").write_text("\n".join(csv_lines))

        print("  Summary (median SLAB / fail-rate / median time):")
        for r in ds_summary:
            fr = r.get("fail_rate_attempted", None)
            fr_str = f"{fr:.3f}" if (
                fr is not None and np.isfinite(to_float_or_nan(fr))) else "NA"
            tmed = to_float_or_nan(r.get("median_ms", np.nan))
            tmed_str = f"{tmed:.4f} ms" if np.isfinite(tmed) else "NA"
            ms = to_float_or_nan(r.get("median_SLAB", np.nan))
            ms_str = f"{ms:.5f}" if np.isfinite(ms) else "NA"
            print(
                f"    {r['method']:12s} | SLAB={ms_str:>10s} | fail={fr_str:>6s} | time={tmed_str:>10s}")

    # Cross-dataset plots
    plots_dir = outdir / "plots_multi"
    plots_dir.mkdir(parents=True, exist_ok=True)
    datasets = args.datasets

    plot_multi_dataset_comparison(plots_dir, all_results, datasets, "SLAB", "SLAB [-]",
                                  "SLAB distribution across datasets (boxplot, no outliers)")
    plot_multi_dataset_comparison(plots_dir, all_results, datasets, "e_q", "e_q [rad]",
                                  "Rotation error across datasets (boxplot, no outliers)")
    plot_multi_dataset_comparison(plots_dir, all_results, datasets, "E_t", "E_t [m]",
                                  "Translation error across datasets (boxplot, no outliers)")
    plot_multi_dataset_comparison(plots_dir, all_results, datasets, "rmse_px", "RMSE [px]",
                                  "Reprojection RMSE across datasets (boxplot, no outliers)")

    plot_cdf_comparison(plots_dir, all_results, datasets,
                        "SLAB", "SLAB [-]", "SLAB CDF per dataset")
    plot_cdf_comparison(plots_dir, all_results, datasets,
                        "e_q", "e_q [rad]", "Rotation error CDF per dataset")
    plot_cdf_comparison(plots_dir, all_results, datasets,
                        "E_t", "E_t [m]", "Translation error CDF per dataset")

    # Pareto uses mean_* now
    plot_pareto_multi(plots_dir, all_summaries, datasets)

    # keep heatmaps on median_* unless you want them on mean_* too
    plot_heatmap_comparison(plots_dir, all_summaries, datasets,
                            "median_SLAB", "Heatmap: median SLAB (lower is better)")
    plot_heatmap_comparison(plots_dir, all_summaries, datasets,
                            "fail_rate_attempted", "Heatmap: failure rate (lower is better)")
    plot_heatmap_comparison(plots_dir, all_summaries, datasets,
                            "median_ms", "Heatmap: median runtime [ms] (lower is better)")
    plot_ranking_table(plots_dir, all_summaries, datasets)

    # Aggregated ranking CSV (mean rank based on median_SLAB across datasets) - unchanged
    methods = sorted({r["method"] for r in all_summaries[datasets[0]]})

    med_slab = {ds: {r["method"]: to_float_or_nan(r.get("median_SLAB", np.nan))
                     for r in all_summaries[ds]} for ds in datasets}
    fail_rate = {ds: {r["method"]: to_float_or_nan(r.get("fail_rate_attempted", np.nan))
                      for r in all_summaries[ds]} for ds in datasets}
    med_ms = {ds: {r["method"]: to_float_or_nan(r.get("median_ms", np.nan))
                   for r in all_summaries[ds]} for ds in datasets}

    def rank_map(values_by_method):
        items = []
        for m, v in values_by_method.items():
            vv = v if np.isfinite(v) else np.inf
            items.append((m, vv))
        items.sort(key=lambda x: x[1])
        return {m: (i + 1) for i, (m, _) in enumerate(items)}

    rank_csv = ["method,mean_rank_SLAB," + ",".join([f"rank_SLAB_{ds}" for ds in datasets]) +
                ",mean_failrate," + ",".join([f"failrate_{ds}" for ds in datasets]) +
                ",mean_ms," + ",".join([f"median_ms_{ds}" for ds in datasets])]

    rank_slab_by_ds = {ds: rank_map(med_slab[ds]) for ds in datasets}

    for m in methods:
        ranks = [rank_slab_by_ds[ds][m] for ds in datasets]
        mean_rank = float(np.mean(ranks))

        frs = np.array([fail_rate[ds][m] for ds in datasets], dtype=np.float64)
        mean_fr = float(np.nanmean(frs)) if np.any(
            np.isfinite(frs)) else np.nan

        tms = np.array([med_ms[ds][m] for ds in datasets], dtype=np.float64)
        mean_tm = float(np.nanmean(tms)) if np.any(
            np.isfinite(tms)) else np.nan

        rank_csv.append(
            f"{m},{mean_rank:.3f}," + ",".join(str(r) for r in ranks) +
            f",{mean_fr:.6f}," + ",".join(f"{v:.6f}" if np.isfinite(v) else "NA" for v in frs) +
            f",{mean_tm:.6f}," +
            ",".join(f"{v:.6f}" if np.isfinite(v) else "NA" for v in tms)
        )

    (outdir / "ranking_aggregated.csv").write_text("\n".join(rank_csv))

    print("\n" + "=" * 80)
    print("[DONE] Outputs written to:")
    print(f" - {outdir.resolve()}")
    print(f" - Per-dataset summaries: {outdir}/<dataset>/summary.csv")
    print(f" - Multi plots: {plots_dir}")
    print(f" - Aggregated ranking CSV: {outdir}/ranking_aggregated.csv")
    print("=" * 80)


if __name__ == "__main__":
    main()
