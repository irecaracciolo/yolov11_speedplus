from pathlib import Path
import cv2

pred_dir = Path(
    "/nfs/home/caracciolo/dataset/speedplus_yolo/predictions/light_large/")
img_dir = Path(
    "/nfs/home/caracciolo/dataset/speedplusv2/lightbox/images/")
img_ext = ".jpg"  # cambia se .jpg ecc

txts = sorted(pred_dir.glob("*.txt"))
print("Pred files:", len(txts))

for p in txts[:20]:  # controlla solo le prime 20
    img_path = img_dir / (p.stem + img_ext)
    im = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        print("Missing image for", p.name, "->", img_path)
        continue
    H, W = im.shape[:2]
    print(p.stem, "->", (W, H))
