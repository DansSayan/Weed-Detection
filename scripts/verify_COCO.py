
import json
from pathlib import Path
from collections import Counter

SORGHUM = Path(
    r"C:\Users\SAYAN\OneDrive\Desktop\Project\major project\Weed Detection\datasets\raw\Sorghum"
)

for file in SORGHUM.rglob("*coco.json"):

    with open(file, encoding="utf-8") as f:
        data = json.load(f)

    print("\nFILE:", file.name)

    print("\nCATEGORY DETAILS:")
    for category in data["categories"]:
        print(category)

    image_map = {
        img["id"]: img["file_name"]
        for img in data["images"]
    }

    print("\nSAMPLE ANNOTATIONS:")

    for ann in data["annotations"][:10]:
        print({
            "image": image_map.get(ann["image_id"]),
            "category_id": ann["category_id"],
            "bbox": ann.get("bbox")
        })

    print("\nCATEGORY COUNTS:")
    print(Counter(
        ann["category_id"]
        for ann in data["annotations"]
    ))
