from pathlib import Path

labels_dir = Path("/nfs/home/caracciolo/dataset/speedplus_yolo/labels/train")

num_files = 0
bad = 0

for txt in labels_dir.glob("*.txt"):
    num_files += 1
    line = txt.read_text().strip()
    if not line:
        print("[VUOTO]", txt.name)
        bad += 1
        continue

    parts = line.split()
    n = len(parts)
    if n != 38:  # 1 cls + 4 bbox + 11*3 kpts
        print("[NUMERI SBAGLIATI]", txt.name, "->", n, "valori (attesi 38)")
        bad += 1
        continue

    vals = list(map(float, parts))
    cls = int(vals[0])
    if cls != 0:
        print("[CLASS ID ≠ 0]", txt.name, "->", cls)
        bad += 1
        continue

    cx, cy, w, h = vals[1:5]
    if not (0 <= cx <= 1 and 0 <= cy <= 1 and w > 0 and h > 0 and w <= 1 and h <= 1):
        print("[BBOX FUORI RANGE]", txt.name, cx, cy, w, h)
        bad += 1
        continue

    kps = vals[5:]
    xs = kps[0::3]
    ys = kps[1::3]
    vs = kps[2::3]

    for i, (x, y, v) in enumerate(zip(xs, ys, vs)):
        if not (0 <= x <= 1 and 0 <= y <= 1):
            print(f"[KP FUORI RANGE] {txt.name} kp{i}: ({x},{y})")
            bad += 1
            break
        if v not in (0.0, 1.0, 2.0):
            print(f"[V FLAG STRANO] {txt.name} kp{i}: vis={v}")
            bad += 1
            break

print(f"File controllati: {num_files}, file problematici: {bad}")
