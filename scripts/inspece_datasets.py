
import os
from pathlib import Path
from collections import Counter

# Change this to your extracted datasets directory
BASE_DIR = Path(r"C:\Users\SAYAN\OneDrive\Desktop\Project\major project\Weed Detection\datasets\raw")

# File extensions to identify
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
ANNOTATION_EXT = {".txt", ".xml", ".json", ".csv", ".yaml", ".yml"}

def inspect_dataset(dataset_path):
    print("\n" + "=" * 65)
    print(f"DATASET: {dataset_path.name}")
    print("=" * 65)

    extension_counts = Counter()
    directories = []

    for root, dirs, files in os.walk(dataset_path):
        current = Path(root)
        dirs[:] = sorted(dirs)

        relative = current.relative_to(dataset_path)
        indent = "  " * len(relative.parts)

        print(f"{indent}{current.name}/")

        for file in sorted(files):
            extension = Path(file).suffix.lower()
            extension_counts[extension] += 1

    print("\nFILE SUMMARY")
    print("-" * 40)

    for ext, count in sorted(extension_counts.items()):
        print(f"{ext or '[no extension]':15} : {count}")

    print("\nTOTAL FILES:", sum(extension_counts.values()))
    print("IMAGES:", sum(extension_counts[e] for e in IMAGE_EXT))
    print("ANNOTATION FILES:",
          sum(extension_counts[e] for e in ANNOTATION_EXT))


if __name__ == "__main__":

    for dataset in BASE_DIR.iterdir():
        if dataset.is_dir():
            inspect_dataset(dataset)
