import os
from pathlib import Path

# Keep Ultralytics config & downloads inside D:\bharatpot hole
project_root = Path(r"D:\bharatpot hole")
os.environ["YOLO_CONFIG_DIR"] = str(project_root / ".ultralytics")

from ultralytics import YOLO, settings

settings.update({
    "datasets_dir": str(project_root / "cache"),
    "weights_dir": str(project_root / "weights"),
    "runs_dir": str(project_root / "runs"),
})

def main():
    weights_dir = project_root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True) 
    base_weights = weights_dir / "yolov8s.pt"

    # Load pretrained YOLOv8s (downloads to weights_dir if not present)
    model = YOLO(str(base_weights))

    # Fine-tune on BharatPotHole (tuned for 6GB RTX 3050 Laptop GPU)
    model.train(
        data=str(project_root / "data.yaml"),
        epochs=50,
        imgsz=640,
        batch=8,
        device=0,
        amp=True,
        patience=15,
        workers=4,
        cache=False,
        project=str(project_root / "runs"),
        name="bharatpothole_yolov8s",
        exist_ok=True,
    )

if __name__ == "__main__":
    main()
