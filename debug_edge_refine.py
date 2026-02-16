#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import cv2
import numpy as np


# -----------------------------
# Tango geometry (same as eval)
# -----------------------------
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


def get_tango_faces() -> List[List[int]]:
    return [
        [0, 1, 2], [0, 2, 3],     # top
        [4, 6, 5], [4, 7, 6],     # bottom

        [0, 4, 5], [0, 5, 1],     # side
        [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3],
        [3, 7, 4], [3, 4, 0],

        [1, 8, 0],
        [2, 9, 1],
        [3, 10, 0],
    ]


def triangle_edges_from_faces(faces: List[List[int]]) -> List[Tuple[int, int]]:
    edges = set()
    for f in faces:
        for i in range(len(f)):
            a = f[i]
            b = f[(i + 1) % len(f)]
            edges.add(tuple(sorted((a, b))))
    return sorted(list(edges))


def load_camera(camera_json: Path) -> Tuple[np.ndarray, int, int]:
    cam = json.loads(camera_json.read_text())
    K = np.array(cam["cameraMatrix"], dtype=float)
    w = int(cam.get("image_width", cam.get("width", 0)))
    h = int(cam.get("image_height", cam.get("height", 0)))
    return K, w, h


def quat_wxyz_to_R(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=float).reshape(4)
    n = float(np.linalg.norm(q))
    if n > 0:
        q = q / n
    # wxyz -> xyzw
    q_xyzw = np.array([q[1], q[2], q[3], q[0]], dtype=float)
    # manual quaternion to R to avoid scipy dep in this debug:
    x, y, z, w = q_xyzw
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    R = np.array([
        [1 - 2*(yy + zz),     2*(xy - wz),       2*(xz + wy)],
        [2*(xy + wz),         1 - 2*(xx + zz),   2*(yz - wx)],
        [2*(xz - wy),         2*(yz + wx),       1 - 2*(xx + yy)],
    ], dtype=float)
    return R


def project_points(K: np.ndarray, R_tango2vbs: np.ndarray, t_vbs: np.ndarray, pts3d_tango: np.ndarray) -> np.ndarray:
    pts3d_tango = np.asarray(pts3d_tango, dtype=float)
    X = (np.asarray(R_tango2vbs, dtype=float).reshape(3, 3) @
         pts3d_tango.T).T + np.asarray(t_vbs, dtype=float).reshape(1, 3)
    x = X[:, 0] / X[:, 2]
    y = X[:, 1] / X[:, 2]
    u = K[0, 0] * x + K[0, 2]
    v = K[1, 1] * y + K[1, 2]
    return np.stack([u, v], axis=1)


def put_text(img: np.ndarray, lines: List[str]) -> np.ndarray:
    out = img.copy()
    y = 18
    for ln in lines:
        cv2.putText(out, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 2, cv2.LINE_AA)
        y += 18
    return out


def make_edges_view(img_bgr: np.ndarray, canny1: int, canny2: int) -> np.ndarray:
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(g, canny1, canny2)
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return edges_bgr


def draw_wireframe(img_bgr: np.ndarray, K: np.ndarray, q_pred_wxyz: np.ndarray, t_pred: np.ndarray,
                   color_bgr: Tuple[int, int, int], thickness: int = 2) -> np.ndarray:
    """
    In eval JSON you saved q_pred_wxyz = R_to_quat_wxyz(R_pred.T)
    where R_pred is TANGO->VBS. So q_pred_wxyz corresponds to VBS->TANGO.
    Therefore: R_tango2vbs = R(q)^T.
    """
    q_pred_wxyz = np.asarray(q_pred_wxyz, dtype=float).reshape(4)
    # Normalize to avoid drift / bad JSON values
    n = float(np.linalg.norm(q_pred_wxyz))
    if n > 0:
        q_pred_wxyz = q_pred_wxyz / n

    R_tango2vbs = quat_wxyz_to_R(q_pred_wxyz)
    uv = project_points(K, R_tango2vbs, t_pred, TANGO_KEYPOINTS)

    edges = triangle_edges_from_faces(get_tango_faces())

    out = img_bgr.copy()
    for a, b in edges:
        p1 = tuple(np.round(uv[a]).astype(int).tolist())
        p2 = tuple(np.round(uv[b]).astype(int).tolist())
        cv2.line(out, p1, p2, color_bgr, thickness, cv2.LINE_AA)
    return out


def mosaic_2x2(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    top = np.hstack([a, b])
    bot = np.hstack([c, d])
    return np.vstack([top, bot])


def pick_examples(detailed: List[Dict[str, Any]], mode: str, n: int) -> List[Dict[str, Any]]:
    rows = []
    for e in detailed:
        pre = e.get("PRE", {})
        fin = e.get("FINAL", {})
        if "e_q_rad" not in pre or "e_q_rad" not in fin:
            continue
        eq_pre = pre["e_q_rad"]
        eq_fin = fin["e_q_rad"]
        if not np.isfinite(eq_pre) or not np.isfinite(eq_fin):
            continue
        improvement = float(eq_pre - eq_fin)

        if mode == "best_final_eq":
            key = float(eq_fin)
        elif mode == "worst_final_eq":
            key = -float(eq_fin)
        elif mode == "best_improvement_eq":
            key = -improvement  # most positive improvement
        elif mode == "worst_improvement_eq":
            key = improvement   # most negative improvement
        else:
            raise ValueError(f"Unknown mode: {mode}")

        rows.append((e, key))

    rows.sort(key=lambda x: x[1])
    return [r[0] for r in rows[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_json", required=True,
                    help="JSON output of sqpnp_refine_eval_speedplus.py")
    ap.add_argument("--images_dir", required=True,
                    help="Folder containing images")
    ap.add_argument("--camera_json", required=True,
                    help="camera.json used in eval")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--mode", default="best_improvement_eq",
                    choices=["best_final_eq", "worst_final_eq", "best_improvement_eq", "worst_improvement_eq"])
    ap.add_argument("--canny1", type=int, default=60)
    ap.add_argument("--canny2", type=int, default=160)
    ap.add_argument("--save_mosaic", action="store_true")
    args = ap.parse_args()

    data = json.loads(Path(args.eval_json).read_text())
    detailed = data.get("detailed_results", [])
    if not isinstance(detailed, list):
        raise SystemExit("Bad JSON: detailed_results missing or not a list")

    K, _, _ = load_camera(Path(args.camera_json))

    chosen = pick_examples(detailed, args.mode, args.n)
    if not chosen:
        raise SystemExit(
            "No valid examples found (missing e_q_rad in PRE/FINAL?).")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_root = Path(args.images_dir)

    for e in chosen:
        fn = Path(e["filename"]).name
        stem = Path(fn).stem

        img = cv2.imread(str(img_root / fn), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] Missing image: {fn}")
            continue

        pre = e["PRE"]
        fin = e["FINAL"]

        q_pre = np.array(pre["q_pred_wxyz"], dtype=float)
        t_pre = np.array(pre["t_pred"], dtype=float)
        q_fin = np.array(fin["q_pred_wxyz"], dtype=float)
        t_fin = np.array(fin["t_pred"], dtype=float)

        eq_pre = float(pre["e_q_rad"])
        eq_fin = float(fin["e_q_rad"])
        improved_deg = np.degrees(eq_pre - eq_fin)

        edge_ok = None
        if isinstance(e.get("edge_refine", None), dict):
            edge_ok = e["edge_refine"].get("success", None)

        lines = [
            f"{fn}",
            f"PRE e_q = {np.degrees(eq_pre):.2f} deg",
            f"FINAL e_q = {np.degrees(eq_fin):.2f} deg",
            f"Δ (PRE-FINAL) = {improved_deg:+.2f} deg",
            f"edge_refine success = {edge_ok}",
        ]

        view_edges = make_edges_view(img, args.canny1, args.canny2)
        view_pre = draw_wireframe(
            img, K, q_pre, t_pre, (255, 0, 0), 2)   # blue
        view_fin = draw_wireframe(
            img, K, q_fin, t_fin, (0, 255, 0), 2)   # green

        overlay = img.copy()
        overlay = cv2.addWeighted(overlay, 1.0, view_edges, 0.35, 0.0)
        overlay = draw_wireframe(overlay, K, q_pre, t_pre, (255, 0, 0), 2)
        overlay = draw_wireframe(overlay, K, q_fin, t_fin, (0, 255, 0), 2)

        view_edges = put_text(view_edges, lines)
        view_pre = put_text(view_pre, lines)
        view_fin = put_text(view_fin, lines)
        overlay = put_text(overlay, lines)

        cv2.imwrite(str(out_dir / f"{stem}_edges.png"), view_edges)
        cv2.imwrite(str(out_dir / f"{stem}_pre.png"), view_pre)
        cv2.imwrite(str(out_dir / f"{stem}_final.png"), view_fin)
        cv2.imwrite(str(out_dir / f"{stem}_overlay.png"), overlay)

        if args.save_mosaic:
            mos = mosaic_2x2(view_edges, view_pre, view_fin, overlay)
            cv2.imwrite(str(out_dir / f"{stem}_mosaic.png"), mos)

        print(f"[OK] Saved views for {fn}")

    print(f"[DONE] Output: {out_dir}")


if __name__ == "__main__":
    main()
