
from pathlib import Path

ROOT = Path(
    r"C:\Users\SAYAN\OneDrive\Desktop\Project\major project\Weed Detection\datasets\unified"
)

for split in ["train", "val", "test"]:

    images = {
        p.stem for p in
        (ROOT / "images" / split).iterdir()
        if p.suffix.lower() in
        {".jpg", ".jpeg", ".png"}
    }

    labels = {
        p.stem for p in
        (ROOT / "labels" / split).glob("*.txt")
    }

    print(f"\n{split.upper()}")

    print("Images:", len(images))
    print("Labels:", len(labels))

    print("Missing labels:", len(images - labels))
    print("Orphan labels:", len(labels - images))
