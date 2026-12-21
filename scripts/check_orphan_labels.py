
from pathlib import Path

WEED_CROP = Path(
    r"C:\Users\SAYAN\OneDrive\Desktop\Project\major project\Weed Detection\datasets\raw\Weed-crop dataset"
)

images = [
    f for f in WEED_CROP.rglob("*")
    if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
]

labels = [
    f for f in WEED_CROP.rglob("*.txt")
    if f.name.lower() != "classes.txt"
]

image_stems = {f.stem for f in images}
label_stems = {f.stem for f in labels}

print("ORPHAN LABELS:")

for label in labels:
    if label.stem not in image_stems:
        print("\nLabel:", label.name)
        print("Location:", label)
        print("Content:")
        print(label.read_text())

print("\nImages:", len(images))
print("Labels:", len(labels))
