from ultralytics import YOLO
from pathlib import Path


MODEL_PATH = Path("models/objets_interdits_yolo11s.pt")


def main():
    """Continue l'entrainement du modèle personnalisé du projet."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle YOLO personnalisé introuvable : {MODEL_PATH}. "
            "Ce projet ne doit pas charger yolov8s.pt, yolo11n.pt ou un modèle préentraîné par défaut."
        )

    model = YOLO(str(MODEL_PATH))

    model.train(
        data="objets_interdits_exam.v2i.yolov8/data.yaml",
        epochs=70,
        imgsz=640,
        device="mps",
        project="runs/detect",
        name="train",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
