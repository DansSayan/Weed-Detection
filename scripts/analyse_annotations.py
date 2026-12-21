
import json
from pathlib import Path
from collections import Counter

BASE = Path(r"C:\Users\SAYAN\OneDrive\Desktop\Project\major project\Weed Detection")

SORGHUM = BASE / "datasets" / "raw" / "Sorghum"
WEED_CROP = BASE / "datasets" / "raw" / "Weed-crop dataset"

# --------------------------------------------------
# 1. Analyze COCO JSON
# --------------------------------------------------

print("\n========== SORGHUM COCO ANALYSIS ==========")

coco_files = list(SORGHUM.rglob("*coco.json"))

for file in coco_files:

    with open(file, encoding="utf-8") as f:
        data = json.load(f)

    print("\nFILE:", file.name)

    categories = {
        c["id"]: c["name"]
        for c in data["categories"]
    }

    print("Categories:", categories)
    print("Images:", len(data["images"]))
    print("Annotations:", len(data["annotations"]))

    class_counts = Counter(
        ann["category_id"]
        for ann in data["annotations"]
    )

    print("Annotation distribution:")

    for class_id, count in sorted(class_counts.items()):
        print(
            categories.get(class_id, "Unknown"),
            ":", count
        )

    # Check annotation types
    segmentation_types = Counter()

    for ann in data["annotations"]:
        segmentation_types[
            "bbox" if ann.get("bbox") else "no_bbox"
        ] += 1

    print("Bounding-box availability:", segmentation_types)

# --------------------------------------------------
# 2. Analyze VIA JSON
# --------------------------------------------------

print("\n========== SORGHUM VIA ANALYSIS ==========")

via_files = [
    f for f in SORGHUM.rglob("*.json")
    if not f.name.lower().endswith("coco.json")
]

for file in via_files:

    try:
        with open(file, encoding="utf-8") as f:
            data = json.load(f)

        classes = Counter()
        total_regions = 0

        for image_data in data.values():

            if not isinstance(image_data, dict):
                continue

            for region in image_data.get("regions", []):

                classname = region.get(
                    "region_attributes", {}
                ).get("classname", "Unknown")

                classes[classname] += 1
                total_regions += 1

        print("\nFILE:", file.name)
        print("Images:", len(data))
        print("Total regions:", total_regions)
        print("Class distribution:", dict(classes))

    except Exception as e:
        print("Error:", file.name, e)

# --------------------------------------------------
# 3. Analyze Weed-Crop YOLO labels
# --------------------------------------------------

print("\n========== WEED-CROP YOLO ANALYSIS ==========")

class_file = next(WEED_CROP.rglob("classes.txt"))
class_names = [
    x.strip()
    for x in class_file.read_text().splitlines()
]

label_files = [
    f for f in WEED_CROP.rglob("*.txt")
    if f.name.lower() != "classes.txt"
]

class_counts = Counter()
invalid_lines = 0
empty_files = 0

for file in label_files:

    lines = file.read_text().splitlines()

    if not lines:
        empty_files += 1

    for line in lines:

        parts = line.split()

        if len(parts) != 5:
            invalid_lines += 1
            continue

        try:
            class_id = int(parts[0])
            coords = list(map(float, parts[1:]))

            if class_id < 0 or class_id >= len(class_names):
                invalid_lines += 1
                continue

            if not all(0 <= x <= 1 for x in coords):
                invalid_lines += 1
                continue

            class_counts[class_id] += 1

        except ValueError:
            invalid_lines += 1

print("Label files:", len(label_files))
print("Total bounding boxes:", sum(class_counts.values()))
print("Empty label files:", empty_files)
print("Invalid annotation lines:", invalid_lines)

print("\nClass distribution:")

for class_id, count in sorted(class_counts.items()):
    print(f"{class_id}: {class_names[class_id]} = {count}")

# --------------------------------------------------
# 4. Check image-label matching
# --------------------------------------------------

print("\n========== IMAGE-LABEL MATCHING ==========")

image_ext = {".jpg", ".jpeg", ".png"}

images = [
    f for f in WEED_CROP.rglob("*")
    if f.suffix.lower() in image_ext
]

label_stems = {f.stem for f in label_files}
image_stems = {f.stem for f in images}

missing_labels = image_stems - label_stems
orphan_labels = label_stems - image_stems

print("Images:", len(images))
print("Images without labels:", len(missing_labels))
print("Labels without images:", len(orphan_labels))

print("Missing label examples:", list(missing_labels)[:10])
print("Orphan label examples:", list(orphan_labels)[:10])
