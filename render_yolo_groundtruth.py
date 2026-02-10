import json
import numpy as np
import cv2
from pathlib import Path

#######################################
# LOAD SPEED+ KEYPOINT GEOMETRY
#######################################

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
    [0.305, -0.579,  0.2515],
])


#######################################
# CAMERA LOADING
#######################################
def load_camera(camera_json):
    with open(camera_json, "r") as f:
        cam = json.load(f)

    W = cam["Nu"]
    H = cam["Nv"]
    K = np.array(cam["cameraMatrix"], dtype=float)

    return K, W, H


#######################################
# QUATERNION → ROTATION MATRIX
#######################################
def quat_to_R(q):
    # SPEED+/SPEED: q_vbs2tango_true è [w, x, y, z]
    w, x, y, z = q
    n = np.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w/n, x/n, y/n, z/n

    R = np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),         2*(x*z + y*w)],
        [2*(x*y + z*w),         1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [2*(x*z - y*w),         2*(y*z + x*w),         1 - 2*(x*x + y*y)]
    ])
    return R


#######################################
# PROJECTION
#######################################
def project_points(K, R, t, P):
    Pc = (P @ R.T) + t.reshape(1, 3)
    Z = Pc[:, 2]
    eps = 1e-9
    Zs = np.where(abs(Z) < eps, eps, Z)

    x = Pc[:, 0] / Zs
    y = Pc[:, 1] / Zs

    uv = (K @ np.vstack([x, y, np.ones_like(x)])).T
    return uv[:, :2], Z, Pc


#######################################
# RAY CASTING VISIBILITY
#######################################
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
    edge1 = v1-v0
    edge2 = v2-v0
    h = np.cross(ray_dir, edge2)
    a = np.dot(edge1, h)
    if abs(a) < eps:
        return False, np.inf
    f = 1.0/a

    s = ray_origin - v0
    u = f*np.dot(s, h)
    if u < 0 or u > 1:
        return False, np.inf
    q = np.cross(s, edge1)
    v = f*np.dot(ray_dir, q)
    if v < 0 or u+v > 1:
        return False, np.inf
    t = f*np.dot(edge2, q)
    if t < eps:
        return False, np.inf
    return True, t


def visibility_raycast(uv, Z, Pc, W, H):
    faces = get_tango_faces()
    flags = []

    for i, ((u, v), z) in enumerate(zip(uv, Z)):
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


#######################################
# DRAWING
#######################################
def draw_keypoints(img, kpts_px, visibility, draw_ids=True):
    """
    Disegna keypoints YOLO/SPEED+ con colori diversi a seconda della visibility.
    Se draw_ids=True, stampa anche l'indice del keypoint accanto al punto.

    v=0 → rosso (non visibile)
    v=1 → giallo (occluso)
    v=2 → verde (visibile)
    """
    for idx, ((x, y), v) in enumerate(zip(kpts_px, visibility)):
        x = int(round(x))
        y = int(round(y))

        # colori in BGR
        if v == 0:
            color = (0, 0, 255)       # rosso
        elif v == 1:
            color = (0, 255, 255)     # giallo
        else:
            color = (0, 255, 0)       # verde

        # disegna il keypoint
        cv2.circle(img, (x, y), 6, color, -1)

        # ID del keypoint
        cv2.putText(img, f"{idx}", (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_bbox(img, kpx, vis, W, H):
    kpx = np.asarray(kpx)

    # usa TUTTI i keypoint, ignorando visibilità
    x1, y1 = kpx.min(axis=0)
    x2, y2 = kpx.max(axis=0)

    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)


#######################################
# MAIN
#######################################
def render_speedplus(image_path, annotation, K, W, H, output_path):
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)

    q = annotation["q_vbs2tango_true"]
    t = annotation["r_Vo2To_vbs_true"]

    R = quat_to_R(q)
    t = np.array(t)

    uv, Z, Pc = project_points(K, R, t, tango_keypoints)

    vis = visibility_raycast(uv, Z, Pc, W, H)

    draw_keypoints(img, uv, vis)
    draw_bbox(img, uv, vis, W, H)

    cv2.imwrite(str(output_path), img)
    print("[OK] Saved:", output_path)


#######################################
# USAGE EXAMPLE
#######################################
if __name__ == "__main__":
    camera_json = "../dataset/speedplusv2/camera.json"
    labels_json = "../dataset/speedplusv2/synthetic/train.json"
    images_root = "../dataset/speedplusv2/synthetic/images/"
    output_dir = "../keypoints/debug_speedplus/"

    out_dir = Path(output_dir)
    out_dir.mkdir(exist_ok=True)

    K, W, H = load_camera(camera_json)

    with open(labels_json, "r") as f:
        data = json.load(f)

    for ann in data[:30]:   # primi 10 per esempio
        filename = ann["filename"]
        img_path = Path(images_root)/filename
        out_img = out_dir/filename

        render_speedplus(img_path, ann, K, W, H, out_img)
