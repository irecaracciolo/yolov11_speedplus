from ultralytics import YOLO
from pathlib import Path
import matplotlib.pyplot as plt
import csv


def plot_training_curves(results_csv_path: Path, save_dir: Path):
    """
    Legge results.csv di Ultralytics e salva due grafici:
    - pose_loss_curves.png  (train/val loss)
    - pose_map_curve.png    (mAP vs epoch)
    """
    epochs = []
    train_loss = []
    val_loss = []
    mAP = []

    with open(results_csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        # stampa i nomi delle colonne disponibili (utile per debug)
        print("[INFO] Colonne in results.csv:", reader.fieldnames)

        for row in reader:
            # epoch
            epochs.append(int(row["epoch"]))

            # loss di training / validation per i keypoints
            # (i nomi delle colonne possono cambiare leggermente fra versioni;
            # qui cerchiamo quelli più probabili, con fallback a 0.0)
            tr = (
                row.get("train/pose_loss")
                or row.get("train/kpt_loss")
                or row.get("train/box_loss")
                or 0.0
            )
            va = (
                row.get("val/pose_loss")
                or row.get("val/kpt_loss")
                or row.get("val/box_loss")
                or 0.0
            )

            train_loss.append(float(tr))
            val_loss.append(float(va))

            # mAP per la pose (colonna tipica: metrics/mAP50-95(P))
            m = (
                row.get("metrics/mAP50-95(P)")
                or row.get("metrics/mAP50-95(B)")
                or row.get("metrics/mAP50(P)")
                or 0.0
            )
            mAP.append(float(m))

    # ---- Grafico 1: loss train/val ----
    plt.figure()
    plt.plot(epochs, train_loss, label="train loss")
    plt.plot(epochs, val_loss, label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Pose / keypoint loss vs epoch")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    out1 = save_dir / "pose_loss_curves.png"
    plt.savefig(out1, dpi=200)
    plt.close()
    print(f"[OK] Salvato grafico loss in: {out1}")

    # ---- Grafico 2: mAP ----
    plt.figure()
    plt.plot(epochs, mAP, label="mAP50-95")
    plt.xlabel("Epoch")
    plt.ylabel("mAP")
    plt.title("mAP vs epoch")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    out2 = save_dir / "pose_map_curve.png"
    plt.savefig(out2, dpi=200)
    plt.close()
    print(f"[OK] Salvato grafico mAP in: {out2}")


def main():
    ROOT = Path(__file__).resolve().parent

    # file YAML del dataset (quello che hai già creato)
    data_yaml = ROOT / "speedplus-pose.yaml"

    # 1) carica il modello pre-addestrato YOLO11 pose "nano"
    model = YOLO("yolo11x-pose.pt")

    # 2) TRAINING
    results = model.train(
        data=str(data_yaml),
        epochs=80,
        imgsz=640,
        batch=16,
        # fliplr=0.0,
        # flipud=0.0,
        # mosaic=0.2,
        # mixup=0.0,

        # opzionali: piccoli cambi geometrici, ma moderati
        # translate=0.02,
        # scale=0.10,
        # degrees=0.0,
        # shear=0.0,
        # perspective=0.0,
    )

    # 3) cartella di output (runs/pose/train...)
    #    Ultralytics salva lì pesi e results.csv
    save_dir = Path(model.trainer.save_dir)
    print(f"[INFO] Risultati salvati in: {save_dir}")

    # 4) path di results.csv
    results_csv = save_dir / "results.csv"
    if not results_csv.exists():
        print("[ERRORE] results.csv non trovato, niente grafici.")
        return

    # 5) genera i grafici a partire da results.csv
    plot_training_curves(results_csv, save_dir)


if __name__ == "__main__":
    main()
