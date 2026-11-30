import os
import sys
from pathlib import Path

project_root = Path(r"D:\bharatpot hole")
os.environ["YOLO_CONFIG_DIR"] = str(project_root / ".ultralytics")

from ultralytics import YOLO


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_or_video_or_folder_path> [conf]")
        sys.exit(1)

    source = sys.argv[1]
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25

    weights = project_root / "runs" / "potholenet_bharatpothole" / "weights" / "best.pt"
    model = YOLO(str(weights))

    model.predict(
        source=source,
        conf=conf,
        device=0,
        save=True,
        project=str(project_root / "runs"),
        name="potholenet_bharatpothole_predictions",
        exist_ok=True,
    )
    print(f"Predictions saved under: {project_root / 'runs' / 'potholenet_bharatpothole_predictions'}")


if __name__ == "__main__":
    main()
