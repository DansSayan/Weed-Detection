from ultralytics import YOLO
import torch
from pathlib import Path
from multiprocessing import freeze_support

def main():
    # Verify GPU
    assert torch.cuda.is_available(), "CUDA GPU not detected!"

    print("Using GPU:", torch.cuda.get_device_name(0))

    # Dataset configuration
    DATA_YAML = "datasets/unified/data.yaml"

    # Load YOLOv8 Nano pretrained model
    model = YOLO("yolov8n.pt")

    # Train baseline model
    results = model.train(
        data=DATA_YAML,
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,
        workers=4,
        patience=20,
        project="runs/weed_detection",
        name="yolov8n_baseline",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        seed=42,
        deterministic=True,
        plots=True,
        save=True,
        verbose=True
    )

    print("\nTraining completed!")

    # Evaluate on validation dataset
    metrics = model.val(
        data=DATA_YAML,
        split="val",
        imgsz=640,
        batch=8,
        device=0
    )

    print("\nValidation Results")
    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)

if __name__ == "__main__":
    freeze_support()  # Optional for ordinary scripts; useful for frozen apps
    main()
