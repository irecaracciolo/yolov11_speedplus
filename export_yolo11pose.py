import argparse
import json
from pathlib import Path
import shutil

import numpy as np

import cv2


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
])


# =======================
# CAMERA & PROJECTION
# =======================
def load_camera(camera_json):
    with open(camera_json, "r") as f:
        cam = json.load(f)

    W = cam["Nu"]
    H = cam["Nv"]
    K = np.array(cam["cameraMatrix"], dtype=float)
    return K, W, H


def quat_to_R(q):
    # SPEED+: [w, x, y, z]
    w, x, y, z = q
    n = np.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w/n, x/n, y/n, z/n

    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])


def project_points(K, R, t, P):
    Pc = (P @ R.T) + t.reshape(1, 3)
    Z = Pc[:, 2]

    eps = 1e-9
    Zs = np.where(np.abs(Z) < eps, eps, Z)

    x = Pc[:, 0] / Zs
    y = Pc[:, 1] / Zs

    uv = (K @ np.vstack([x, y, np.ones_like(x)])).T
    return uv[:, :2], Z, Pc


# =======================
# OCCLUSION (RAYCAST)
# =======================
def get_tango_faces():
    return [
        [0, 1, 2], [0, 2, 3],
        [4, 6, 5], [4, 7, 6],
        [1, 2, 6], [1, 6, 5],
        [0, 7, 4], [0, 3, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
    ]


def ray_triangle_intersection(ray_origin, ray_dir, v0, v1, v2, eps=1e-6):
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = np.cross(ray_dir, edge2)
    a = np.dot(edge1, h)
    if abs(a) < eps:
        return False, np.inf
    f = 1.0 / a

    s = ray_origin - v0
    u = f * np.dot(s, h)
    if u < 0 or u > 1:
        return False, np.inf
    q = np.cross(s, edge1)
    v = f * np.dot(ray_dir, q)
    if v < 0 or (u + v) > 1:
        return False, np.inf

    t = f * np.dot(edge2, q)
    if t < eps:
        return False, np.inf
    return True, t


def visibility_raycast(uv, Z, Pc, W, H):
    faces = get_tango_faces()
    flags = []

    for i, ((u, v), z) in enumerate(zip(uv, Z)):
        # fuori immagine / dietro camera -> v=0
        in_front = z > 0
        in_img = (0 <= u < W and 0 <= v < H)
        if not (in_front and in_img):
            flags.append(0)
            continue

        ray_origin = np.array([0.0, 0.0, 0.0])
        key = Pc[i]
        ray = key - ray_origin
        dist = np.linalg.norm(ray)
        ray /= dist

        occluded = False
        for fidx in faces:
            if i in fidx:
                continue
            v0, v1, v2 = Pc[fidx]
            hit, t = ray_triangle_intersection(ray_origin, ray, v0, v1, v2)
            if hit and t < dist - 1e-4:
                occluded = True
                break

        flags.append(1 if occluded else 2)

    return flags


# =======================
# EXPORT YOLO
# =======================
def export_speedplus_to_yolo(camera_json, subset_json, output_dir):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # split = 'train' o 'val' (nome della cartella finale)
    split = out_dir.name

    # root YOLO: .../speedplus_yolo
    yolo_root = out_dir.parent.parent

    # destinazione immagini YOLO
    img_dest_root = yolo_root / "images" / split
    img_dest_root.mkdir(parents=True, exist_ok=True)

    # sorgente immagini SPEED+:
    # se subset_json = ../dataset/speedplusv2/synthetic/train.json
    # allora immagini stanno in ../dataset/speedplusv2/synthetic/images
    subset_path = Path(subset_json).resolve()
    speed_synth_root = subset_path.parent          # .../synthetic
    img_src_root = speed_synth_root / "images"

    # --- elenco completo delle immagini presenti nella cartella sorgente ---
    all_imgs = sorted(p.name for p in img_src_root.glob("*.jpg"))
    all_imgs_set = set(all_imgs)
    n_imgs_src = len(all_imgs_set)

    K, W, H = load_camera(camera_json)

    with open(subset_json, "r") as f:
        annotations = json.load(f)

    # insieme dei filename che compaiono nel JSON (indipendentemente dal fatto
    # che poi li useremo o li scarteremo per pose/keypoint)
    json_filenames = {ann["filename"] for ann in annotations}
    n_in_json = len(json_filenames)

    print(f"[INFO] working dir    : {Path.cwd()}")
    print(f"[INFO] camera file    : {camera_json}")
    print(f"[INFO] subset json    : {subset_json}")
    print(f"[INFO] label dest dir : {out_dir.resolve()}")
    print(f"[INFO] img src dir    : {img_src_root}")
    print(f"[INFO] img dest dir   : {img_dest_root}")
    print(f"[INFO] num images ann : {len(annotations)}")
    print(f"[INFO] split          : {split}")
    print(f"[INFO] img totali in cartella images : {n_imgs_src}")
    print(f"[INFO] img referenziate nel JSON     : {n_in_json}")

    n_total = 0
    n_written = 0
    n_excluded_no_pose = 0
    n_excluded_no_visible = 0
    n_missing_img = 0

    for ann in annotations:
        n_total += 1
        image_id = ann["filename"]

        # ---- CHECK presenza pose nel JSON ----
        q_val = ann.get("q_vbs2tango_true", None)
        t_val = ann.get("r_Vo2To_vbs_true", None)
        if q_val is None or t_val is None:
            n_excluded_no_pose += 1
            continue

        q = np.array(ann["q_vbs2tango_true"], dtype=float)
        t = np.array(ann["r_Vo2To_vbs_true"], dtype=float)

        R = quat_to_R(q)
        uv, Z, Pc = project_points(K, R, t, tango_keypoints)

        # visibilità (0/1/2)
        vis = visibility_raycast(uv, Z, Pc, W, H)

        # mask keypoint visibili (v>0)
        mask = np.array(vis) > 0
        if mask.sum() == 0:
            # nessun keypoint nel campo visivo -> escludo immagine
            n_excluded_no_visible += 1
            continue

         # ---- controllo e copia immagine ----
        src_img = img_src_root / image_id
        if not src_img.exists():
            print("[MISSING IMG]", src_img)
            n_missing_img += 1
            continue

        dst_img = img_dest_root / image_id
        shutil.copy2(src_img, dst_img)

        # ---- BBOX ----
        visible_uv = uv[mask]
        x1, y1 = visible_uv.min(axis=0)
        x2, y2 = visible_uv.max(axis=0)

        bw = x2 - x1
        bh = y2 - y1
        bx = x1 + bw / 2.0
        by = y1 + bh / 2.0

        # normalizzati
        bx_n = bx / W
        by_n = by / H
        bw_n = bw / W
        bh_n = bh / H

        # keypoint normalizzati (clippati in [0,1])
        kps = []
        for (u, v), vflag in zip(uv, vis):
            u_n = np.clip(u / (W - 1), 0.0, 1.0)
            v_n = np.clip(v / (H - 1), 0.0, 1.0)

            kps.extend([u_n, v_n, int(vflag)])

        line_parts = [0, bx_n, by_n, bw_n, bh_n] + kps
        line_str = " ".join(f"{p:.6f}" if isinstance(p, float) else str(p)
                            for p in line_parts)

        out_path = out_dir / (Path(image_id).stem + ".txt")
        with open(out_path, "w") as f:
            f.write(line_str + "\n")
        n_written += 1

    # immagini presenti in images/ ma mai referenziate dal JSON di questo subset
    n_unreferenced = n_imgs_src - n_in_json

    print("\n[SUMMARY]")
    print(f"  Annotazioni totali        : {n_total}")
    print(f"  Label/immagini scritte    : {n_written}")
    print(f"  Escluse (pose assente)    : {n_excluded_no_pose}")
    print(f"  Escluse (no keypoint vis) : {n_excluded_no_visible}")
    print(f"  Escluse (img mancante)    : {n_missing_img}")
    print(f"  Img totali in cartella images      : {n_imgs_src}")
    print(f"  Img referenziate nel JSON          : {n_in_json}")
    print(f"  Img in images ma non nel JSON      : {n_unreferenced}")
    print(f"[OK] written {n_written} label files in {out_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Export SPEED+ annotations to YOLOv11 pose format"
    )
    parser.add_argument("--camera", required=True,
                        help="path to camera.json")
    parser.add_argument("--subset_json", required=True,
                        help="SPEED+ subset json (e.g. synthetic/train.json)")
    parser.add_argument("--output_dir", required=True,
                        help="directory where YOLO txt labels will be saved")

    args = parser.parse_args()
    export_speedplus_to_yolo(args.camera, args.subset_json, args.output_dir)


if __name__ == "__main__":
    main()
