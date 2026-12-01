import os
from pathlib import Path

project_root = Path(r"D:\bharatpot hole")
os.environ["YOLO_CONFIG_DIR"] = str(project_root / ".ultralytics")

from ultralytics import YOLO, settings

settings.update({
    "datasets_dir": str(project_root / "cache"), 
    "weights_dir": str(project_root / "weights"), 
    "runs_dir": str(project_root / "runs"),
})


def main():
    base_weights = project_root / "weights" / "potholenet_v1" / "Vision Classification.pt"
    model = YOLO(str(base_weights))

    model.train(
        data=str(project_root / "data.yaml"),
        epochs=20,
        imgsz=640,
        batch=4,
        device=0,
        amp=True,
        freeze=10,
        lr0=0.0005,
        patience=10,
        workers=4,
        cache=False,
        project=str(project_root / "runs"),
        name="potholenet_bharatpothole",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
