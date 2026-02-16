#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def binned_stats(x, y, bins=20, min_count=10):
    edges = np.linspace(np.min(x), np.max(x), bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.digitize(x, edges) - 1

    mean = np.full(bins, np.nan)
    p25 = np.full(bins, np.nan)
    p75 = np.full(bins, np.nan)

    for b in range(bins):
        sel = (idx == b)
        if sel.sum() >= min_count:
            yy = y[sel]
            mean[b] = np.mean(yy)
            p25[b] = np.percentile(yy, 25)
            p75[b] = np.percentile(yy, 75)

    return centers, mean, p25, p75


def plot_band(ax, x, mean, p25, p75, label, ylabel):
    m = np.isfinite(mean)
    ax.plot(x[m], mean[m], marker="o", linewidth=1.5, label=label)
    ax.fill_between(x[m], p25[m], p75[m], alpha=0.25)
    ax.set_xlabel("Relative distance (m)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_json", required=True)
    parser.add_argument("--gt_json", required=True)
    parser.add_argument("--stage", default="final")
    parser.add_argument("--bins", type=int, default=20)
    parser.add_argument("--out", default="xyz_error_vs_distance.png")
    args = parser.parse_args()

    pred = json.loads(Path(args.pred_json).read_text())
    gt = json.loads(Path(args.gt_json).read_text())

    # Build GT map
    gt_map = {item["filename"]: np.array(item["r_Vo2To_vbs_true"], dtype=float)
              for item in gt}

    dist = []
    ex, ey, ez = [], [], []
    er = []

    for row in pred["detailed_results"]:
        filename = row["filename"]
        if filename not in gt_map:
            continue

        entry = row[args.stage]
        t_pred = np.array(entry["t"], dtype=float)
        t_gt = gt_map[filename]

        dt = t_pred - t_gt
        d = np.linalg.norm(t_gt)

        dist.append(d)
        ex.append(dt[0])
        ey.append(dt[1])
        ez.append(dt[2])
        er.append(np.degrees(entry["e_q_rad"]))

    dist = np.array(dist)
    ex = np.array(ex)
    ey = np.array(ey)
    ez = np.array(ez)
    er = np.array(er)

    # Compute binned stats
    c1, m1, a1, b1 = binned_stats(dist, ex, bins=args.bins)
    c2, m2, a2, b2 = binned_stats(dist, ey, bins=args.bins)
    c3, m3, a3, b3 = binned_stats(dist, ez, bins=args.bins)
    c4, m4, a4, b4 = binned_stats(dist, er, bins=args.bins)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

    plot_band(axes[0], c1, m1, a1, b1, "Error_x", r"$E_T$ (m)")
    plot_band(axes[0], c2, m2, a2, b2, "Error_y", r"$E_T$ (m)")

    plot_band(axes[1], c3, m3, a3, b3, "Error_z", r"$E_T$ (m)")

    plot_band(axes[2], c4, m4, a4, b4, "Error_R", r"$E_R$ (deg)")

    fig.suptitle("Mean error vs relative distance (25–75 percentile band)")
    fig.savefig(args.out, dpi=200)
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
