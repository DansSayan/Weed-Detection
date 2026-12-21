
import json
import random
import shutil
from pathlib import Path
from collections import Counter

import cv2
import yaml
import pandas as pd
from tqdm import tqdm


# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT = Path(
    r"C:\Users\SAYAN\OneDrive\Desktop\Project\major project\Weed Detection"
)

RAW = PROJECT / "datasets" / "raw"
OUTPUT = PROJECT / "datasets" / "unified"

SORGHUM_ROOT = RAW / "Sorghum"
WEED_ROOT = RAW / "Weed-crop dataset"

RANDOM_SEED = 42

random.seed(RANDOM_SEED)

CLASSES = {
    0: "Crop",
    1: "Grass Weed",
    2: "Broadleaf Weed"
}

# Original Weed-Crop IDs -> unified IDs
WEED_MAPPING = {
    0: 0,   # Blackbean
    1: 0,   # Canola
    2: 0,   # Corn
    3: 0,   # Field Pea
    4: 0,   # Flax
    5: 2,   # Horseweed
    6: 2,   # Kochia
    7: 0,   # Lentil
    8: 2,   # Ragweed
    9: 2,   # Redroot Pigweed
    10: 0,  # Soybean
    11: 0,  # Sugar beet
    12: 2   # Waterhemp
}

# =====================================================
# 2. PREPARE OUTPUT DIRECTORIES
# =====================================================

if OUTPUT.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT}\n"
        "Rename or move it before running this script. "
        "Original data will not be overwritten."
    )

for split in ["train", "val", "test"]:

    (OUTPUT / "images" / split).mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )


manifest = []
stats = Counter()
class_counts = Counter()
errors = []


# =====================================================
# 3. HELPER FUNCTIONS
# =====================================================

def find_image(folder, filename):

    # First check the annotation's own directory
    direct = folder / filename

    if direct.is_file():
        return direct

    # Search recursively if necessary
    matches = [
        p for p in folder.rglob("*")
        if p.is_file() and p.name.lower() == filename.lower()
    ]

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous image filename: {filename}"
        )

    return None


def convert_bbox(bbox, width, height):

    x, y, w, h = map(float, bbox)

    if w <= 0 or h <= 0:
        return None

    # Clip box to image boundaries
    x1 = max(0, min(x, width))
    y1 = max(0, min(y, height))
    x2 = max(0, min(x + w, width))
    y2 = max(0, min(y + h, height))

    if x2 <= x1 or y2 <= y1:
        return None

    xc = ((x1 + x2) / 2) / width
    yc = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height

    return xc, yc, bw, bh


def save_sample(image_path, labels, split,
                source, original_name):

    image = cv2.imread(str(image_path))

    if image is None:
        errors.append(f"Unreadable image: {image_path}")
        return False

    h, w = image.shape[:2]

    output_name = f"{source}_{image_path.stem}"

    output_image = (
        OUTPUT / "images" / split /
        f"{output_name}{image_path.suffix.lower()}"
    )

    output_label = (
        OUTPUT / "labels" / split /
        f"{output_name}.txt"
    )

    if output_image.exists() or output_label.exists():
        errors.append(f"Duplicate output name: {output_name}")
        return False

    valid_lines = []

    for class_id, bbox in labels:

        if source == "weedcrop":
            xc, yc, bw, bh = bbox

            if (
                bw <= 0 or bh <= 0
                or xc - bw / 2 < 0
                or yc - bh / 2 < 0
                or xc + bw / 2 > 1
                or yc + bh / 2 > 1
            ):
                stats["invalid_boxes"] += 1
                continue

        else:
            converted = convert_bbox(bbox, w, h)

            if converted is None:
                stats["invalid_boxes"] += 1
                continue

            xc, yc, bw, bh = converted

        valid_lines.append(
            f"{class_id} "
            f"{xc:.6f} {yc:.6f} "
            f"{bw:.6f} {bh:.6f}"
        )

        class_counts[class_id] += 1

    shutil.copy2(image_path, output_image)

    # Empty label files are valid for images with no objects
    output_label.write_text(
        "\n".join(valid_lines),
        encoding="utf-8"
    )

    manifest.append({
        "filename": output_image.name,
        "split": split,
        "source": source,
        "original_filename": original_name,
        "image_width": w,
        "image_height": h,
        "valid_annotations": len(valid_lines)
    })

    stats[f"{source}_{split}"] += 1

    return True


# =====================================================
# 4. PROCESS SORGHUM COCO DATASET
# =====================================================

print("\n========== PROCESSING SORGHUM ==========")

coco_files = list(SORGHUM_ROOT.rglob("*coco.json"))

if len(coco_files) != 3:
    raise ValueError(
        f"Expected 3 Sorghum COCO files, found {len(coco_files)}"
    )

for coco_file in sorted(coco_files):

    name = coco_file.name.lower()

    if name.startswith("train"):
        split = "train"

    elif name.startswith("validate"):
        split = "val"

    elif name.startswith("test"):
        split = "test"

    else:
        raise ValueError(f"Unknown split: {coco_file.name}")

    with open(coco_file, encoding="utf-8") as f:
        data = json.load(f)

    # Verified category mapping:
    # COCO 1 = Sorghum, 2 = Grass, 3 = BLweed

    category_mapping = {
        1: 0,
        2: 1,
        3: 2
    }

    grouped = {}

    for ann in data["annotations"]:

        image_id = ann["image_id"]
        category = ann["category_id"]

        if category not in category_mapping:
            errors.append(
                f"Unknown Sorghum category: {category}"
            )
            continue

        grouped.setdefault(image_id, []).append(
            (category_mapping[category], ann["bbox"])
        )

    for img_info in tqdm(
        data["images"],
        desc=f"Sorghum {split}"
    ):

        image_path = find_image(
            coco_file.parent,
            img_info["file_name"]
        )

        if image_path is None:
            errors.append(
                f"Missing Sorghum image: {img_info['file_name']}"
            )
            continue

        labels = grouped.get(img_info["id"], [])

        save_sample(
            image_path,
            labels,
            split,
            "sorghum",
            img_info["file_name"]
        )


# =====================================================
# 5. PROCESS WEED-CROP DATASET
# =====================================================

print("\n========== PROCESSING WEED-CROP ==========")

class_file = next(
    WEED_ROOT.rglob("classes.txt")
)

original_classes = [
    line.strip()
    for line in class_file.read_text(
        encoding="utf-8"
    ).splitlines()
]

weed_images = sorted([
    p for p in WEED_ROOT.rglob("*")
    if p.is_file()
    and p.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }
])

# Exclude orphan labels automatically:
# only images with matching labels are used

valid_pairs = []

for image_path in weed_images:

    label_path = image_path.with_suffix(".txt")

    if not label_path.exists():
        errors.append(
            f"Missing Weed-Crop label: {image_path.name}"
        )
        continue

    valid_pairs.append((image_path, label_path))


# Deterministic image-level split
random.shuffle(valid_pairs)

total = len(valid_pairs)

n_train = round(total * 0.70)
n_val = round(total * 0.20)

weed_splits = {
    "train": valid_pairs[:n_train],
    "val": valid_pairs[n_train:n_train + n_val],
    "test": valid_pairs[n_train + n_val:]
}


for split, pairs in weed_splits.items():

    for image_path, label_path in tqdm(
        pairs,
        desc=f"Weed-Crop {split}"
    ):

        labels = []

        for line in label_path.read_text(
            encoding="utf-8"
        ).splitlines():

            if not line.strip():
                continue

            values = line.split()

            if len(values) != 5:
                errors.append(
                    f"Malformed label: {label_path.name}"
                )
                continue

            try:
                original_id = int(values[0])
                coords = list(map(float, values[1:]))

            except ValueError:
                errors.append(
                    f"Invalid values: {label_path.name}"
                )
                continue

            if original_id not in WEED_MAPPING:
                errors.append(
                    f"Unknown Weed-Crop class: {original_id}"
                )
                continue

            if not all(
                0 <= value <= 1 for value in coords
            ):
                errors.append(
                    f"Out-of-range coordinates: {label_path.name}"
                )
                continue

            unified_id = WEED_MAPPING[original_id]

            xc, yc, bw, bh = coords

            labels.append((
                unified_id,
                [xc, yc, bw, bh]
            ))

        save_sample(
            image_path,
            labels,
            split,
            "weedcrop",
            image_path.name
        )


# =====================================================
# 6. GENERATE YOLO DATA CONFIGURATION
# =====================================================

yaml_data = {
    "path": str(OUTPUT.resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": 3,
    "names": [
        CLASSES[0],
        CLASSES[1],
        CLASSES[2]
    ]
}

with open(
    OUTPUT / "data.yaml",
    "w",
    encoding="utf-8"
) as f:

    yaml.safe_dump(
        yaml_data,
        f,
        sort_keys=False
    )


# =====================================================
# 7. GENERATE MANIFEST
# =====================================================

df = pd.DataFrame(manifest)

df.to_csv(
    OUTPUT / "dataset_manifest.csv",
    index=False
)


# =====================================================
# 8. GENERATE STATISTICS
# =====================================================

report = []

report.append("UNIFIED DATASET STATISTICS")
report.append("=" * 45)

report.append(f"Total images: {len(manifest)}")

for split in ["train", "val", "test"]:

    count = sum(
        1 for item in manifest
        if item["split"] == split
    )

    report.append(f"{split}: {count} images")

report.append("\nCLASS DISTRIBUTION")

for class_id, name in CLASSES.items():

    report.append(
        f"{class_id} - {name}: "
        f"{class_counts[class_id]}"
    )

report.append(
    f"\nInvalid boxes: {stats['invalid_boxes']}"
)

report.append("\nERRORS")

report.extend(errors if errors else ["None"])

report_text = "\n".join(report)

(OUTPUT / "dataset_statistics.txt").write_text(
    report_text,
    encoding="utf-8"
)

print("\n" + report_text)

print("\nDataset creation completed.")
print("Output:", OUTPUT)
