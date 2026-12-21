from pathlib import Path
from multiprocessing import freeze_support

from ultralytics import YOLO


def main():
    project_root = Path(__file__).resolve().parents[1]
    weights = (
        project_root
        / "runs"
        / "detect"
        / "runs"
        / "weed_detection"
        / "yolov8n_baseline"
        / "weights"
        / "best.pt"
    )
    data_yaml = project_root / "datasets" / "unified" / "data.yaml"

    if not weights.is_file():
        raise FileNotFoundError(f"Trained weights not found: {weights}")

    model = YOLO(str(weights))

    metrics = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=640,
        batch=8,
        device=0
    )

    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)


if __name__ == "__main__":
    freeze_support()
    main()