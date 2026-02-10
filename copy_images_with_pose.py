import argparse
import json
import shutil
from pathlib import Path


def has_pose(ann: dict) -> bool:
    """True if annotation contains a valid pose (quat + translation)."""
    q = ann.get("q_vbs2tango_true", None)
    t = ann.get("r_Vo2To_vbs_true", None)
    if q is None or t is None:
        return False
    if not (isinstance(q, (list, tuple)) and isinstance(t, (list, tuple))):
        return False
    if len(q) != 4 or len(t) != 3:
        return False
    return True


def copy_images_with_pose(subset_json: Path, images_root: Path, output_dir: Path) -> None:
    subset = json.loads(subset_json.read_text())

    if isinstance(subset, dict):
        annotations = subset.get("annotations", [])
    elif isinstance(subset, list):
        annotations = subset
    else:
        raise TypeError(f"Unexpected JSON root type: {type(subset)}")

    output_dir.mkdir(parents=True, exist_ok=True)

    n_total = 0
    n_pose = 0
    n_missing = 0

    for ann in annotations:
        n_total += 1
        if not has_pose(ann):
            continue

        fname = ann.get("filename")
        if not fname:
            continue

        src = images_root / fname
        dst = output_dir / fname
        dst.parent.mkdir(parents=True, exist_ok=True)

        if not src.exists():
            n_missing += 1
            print(f"[WARN] missing image: {src}")
            continue

        shutil.copy2(src, dst)
        n_pose += 1

    print(f"[DONE] total anns: {n_total}")
    print(f"[DONE] copied (pose): {n_pose}")
    print(f"[DONE] missing files: {n_missing}")
    print(f"[DONE] output: {output_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset_json", type=str, required=True,
                    help="e.g. .../sunlamp/train.json")
    ap.add_argument("--images_root", type=str, required=True,
                    help="root folder containing images referenced by filename")
    ap.add_argument("--output_dir", type=str, required=True,
                    help="where to copy images with pose")
    args = ap.parse_args()

    copy_images_with_pose(Path(args.subset_json), Path(
        args.images_root), Path(args.output_dir))


if __name__ == "__main__":
    main()
