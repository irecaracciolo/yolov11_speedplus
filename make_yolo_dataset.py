import json
from pathlib import Path
import shutil

# ====== Percorsi CORRETTI ======
ROOT = Path(__file__).resolve().parent

# Root dei dataset
DATA_ROOT = ROOT / ".." / "dataset"

# Dataset SPEED+ v2 (synthetic)
speed_root = DATA_ROOT / "speedplusv2" / "synthetic"
img_root = speed_root / "images"

# Dataset YOLO (dove hai già images/, labels/, synth_train/, synth_val/, ...)
yolo_root = DATA_ROOT / "speedplus_yolo"


def copy_split(json_name, split):
    json_path = speed_root / json_name
    if not json_path.exists():
        raise FileNotFoundError(f"File JSON non trovato: {json_path}")

    with open(json_path, "r") as f:
        data = json.load(f)

    img_dest = yolo_root / "images" / split
    lbl_dest = yolo_root / "labels" / split
    img_dest.mkdir(parents=True, exist_ok=True)
    lbl_dest.mkdir(parents=True, exist_ok=True)

    src_lbl_root = yolo_root / "labels" / split

    if not src_lbl_root.exists():
        raise FileNotFoundError(f"Etichette non trovate: {src_lbl_root}")

    print(f"[INFO] Processing {split}")

    excluded = 0
    copied = 0

    for obj in data:
        filename = obj["filename"]

        src_img = img_root / filename
        src_lbl = src_lbl_root / filename.replace(".jpg", ".txt")

        # Se NON esiste la label → NON copiare l’immagine
        if not src_lbl.exists():
            excluded += 1
            continue

        # Copia immagine
        if src_img.exists():
            shutil.copy2(src_img, img_dest / filename)
        else:
            print("[MISSING IMG]", src_img)
            excluded += 1
            continue

        # Copia label
        shutil.copy2(src_lbl, lbl_dest / src_lbl.name)

        copied += 1

    print(f"[DONE] Split {split}:")
    print(f"   Immagini copiate : {copied}")
    print(f"   Immagini escluse : {excluded}")


if __name__ == "__main__":
    copy_split("train.json", "train")
    copy_split("validation.json", "val")
