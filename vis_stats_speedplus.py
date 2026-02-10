#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np


def parse_line(parts, n_kpts=11):
    """
    Supporta:
    A) cls x y w h (x y v)*n
    B) cls x y w h conf (x y v)*n
    C) cls (x y v)*n   <-- il tuo caso "solo kpt"
    """
    L = len(parts)
    exp = 3*n_kpts

    if L == 1 + 4 + exp:          # bbox no conf
        kp_start = 5
    elif L == 1 + 4 + 1 + exp:    # bbox + conf
        kp_start = 6
    elif L == 1 + exp:            # solo kpt
        kp_start = 1
    else:
        return None

    kp = np.array(list(map(float, parts[kp_start:])), dtype=float)
    v = kp.reshape(n_kpts, 3)[:, 2].astype(int)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--n_kpts", type=int, default=11)
    args = ap.parse_args()

    pred_dir = Path(args.pred_dir)
    files = sorted(pred_dir.glob("*.txt"))
    if not files:
        raise SystemExit("No .txt files found")

    counts_global = np.zeros(3, dtype=int)   # [v0,v1,v2]
    counts_per_kp = np.zeros((args.n_kpts, 3), dtype=int)
    n_ok = 0
    n_any_v0 = 0

    for f in files:
        txt = f.read_text().strip()
        if not txt:
            continue
        # prendi la prima riga; se vuoi puoi anche fare best-conf qui
        parts = txt.splitlines()[0].split()
        v = parse_line(parts, n_kpts=args.n_kpts)
        if v is None:
            continue

        n_ok += 1
        counts_global[0] += int(np.sum(v == 0))
        counts_global[1] += int(np.sum(v == 1))
        counts_global[2] += int(np.sum(v == 2))

        for i in range(args.n_kpts):
            counts_per_kp[i, 0] += int(v[i] == 0)
            counts_per_kp[i, 1] += int(v[i] == 1)
            counts_per_kp[i, 2] += int(v[i] == 2)

        if np.any(v == 0):
            n_any_v0 += 1

    tot_kp = counts_global.sum()
    print(f"files_total: {len(files)}")
    print(f"files_parsed_ok: {n_ok}")
    print(
        f"global vis counts: v0={counts_global[0]} v1={counts_global[1]} v2={counts_global[2]} (tot={tot_kp})")
    if tot_kp > 0:
        print(
            f"global fractions: v0={counts_global[0]/tot_kp:.4f} v1={counts_global[1]/tot_kp:.4f} v2={counts_global[2]/tot_kp:.4f}")
    print(
        f"images with any v==0: {n_any_v0}/{n_ok} = {n_any_v0/max(n_ok, 1):.4f}\n")

    print("per-keypoint fractions (rows=kpt idx, cols=v0 v1 v2):")
    for i in range(args.n_kpts):
        row = counts_per_kp[i]
        s = row.sum()
        if s == 0:
            print(f"{i:02d}: (no data)")
        else:
            print(f"{i:02d}: {row[0]/s:.4f}  {row[1]/s:.4f}  {row[2]/s:.4f}")


if __name__ == "__main__":
    main()
