#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import numpy as np
import argparse
import matplotlib.pyplot as plt
from collections import defaultdict


def finite(a):
    a = np.asarray(a, dtype=float)
    return a[np.isfinite(a)]


def stats(name, arr):
    arr = finite(arr)
    if arr.size == 0:
        print(f"{name}: N=0")
        return
    print(f"{name}:")
    print(f"  N     = {arr.size}")
    print(f"  mean  = {np.mean(arr):.6f}")
    print(f"  median= {np.median(arr):.6f}")
    print(f"  p90   = {np.percentile(arr, 90):.6f}")
    print()


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True, help="Unified eval JSON")
    parser.add_argument("--save_prefix", default=None,
                        help="If set, saves plots with this prefix")
    args = parser.parse_args()

    with open(args.json, "r") as f:
        data = json.load(f)

    dets = data["detailed_results"]

    slab_pre = []
    slab_fin = []
    delta_slab = []
    delta_accepted = []

    eq_initial = []
    et_initial = []
    inliers_list = []

    for d in dets:

        b = d["baseline"]
        f = d["final"]

        if b["SLAB"] is None:
            continue

        s0 = b["SLAB"]
        s1 = f["SLAB"]
        delta = s1 - s0

        slab_pre.append(s0)
        slab_fin.append(s1)
        delta_slab.append(delta)

        if delta < 0:
            delta_accepted.append(delta)

        eq_initial.append(b["e_q_rad"])
        et_initial.append(b["e_t"])
        inliers_list.append(len(d["idx_inliers"]))

    slab_pre = np.array(slab_pre)
    slab_fin = np.array(slab_fin)
    delta_slab = np.array(delta_slab)
    delta_accepted = np.array(delta_accepted)
    eq_initial = np.array(eq_initial)
    et_initial = np.array(et_initial)
    inliers_list = np.array(inliers_list)

    print("\n==============================")
    print("GLOBAL REFINEMENT ANALYSIS")
    print("==============================\n")

    stats("SLAB baseline", slab_pre)
    stats("SLAB final", slab_fin)
    stats("ΔSLAB (all)", delta_slab)
    stats("ΔSLAB (accepted only)", delta_accepted)

    improvement_rate = np.mean(delta_slab < 0)
    print(f"Improvement rate: {improvement_rate*100:.2f}%")
    print()

    # ============================================================
    # Improvement vs inliers
    # ============================================================

    print("==============================")
    print("ΔSLAB vs number of inliers")
    print("==============================\n")

    grouped = defaultdict(list)

    for n, dlt in zip(inliers_list, delta_slab):
        grouped[n].append(dlt)

    for n in sorted(grouped.keys()):
        vals = np.array(grouped[n])
        print(
            f"Inliers={n:2d} | N={len(vals):4d} | mean ΔSLAB={np.mean(vals):.6f}")

    # ============================================================
    # Correlation with initial errors
    # ============================================================

    print("\n==============================")
    print("Correlation analysis")
    print("==============================\n")

    corr_eq = np.corrcoef(eq_initial, delta_slab)[0, 1]
    corr_et = np.corrcoef(et_initial, delta_slab)[0, 1]

    print(f"Corr(ΔSLAB, initial e_q): {corr_eq:.4f}")
    print(f"Corr(ΔSLAB, initial e_t): {corr_et:.4f}")
    print()

    # ============================================================
    # PLOTS
    # ============================================================

    plt.figure(figsize=(8, 5))
    plt.hist(slab_pre, bins=50, alpha=0.5, label="Baseline")
    plt.hist(slab_fin, bins=50, alpha=0.5, label="Final")
    plt.legend()
    plt.title("SLAB distribution before/after refinement")
    if args.save_prefix:
        plt.savefig(f"{args.save_prefix}_slab_hist.png", dpi=200)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.scatter(inliers_list, delta_slab, alpha=0.3)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Number of inliers")
    plt.ylabel("ΔSLAB (final - baseline)")
    plt.title("Refinement impact vs inliers")
    if args.save_prefix:
        plt.savefig(f"{args.save_prefix}_inliers_vs_delta.png", dpi=200)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.scatter(eq_initial, delta_slab, alpha=0.3)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Initial e_q [rad]")
    plt.ylabel("ΔSLAB")
    plt.title("Refinement impact vs initial orientation error")
    if args.save_prefix:
        plt.savefig(f"{args.save_prefix}_eq_vs_delta.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
