
from pathlib import Path
import json

BASE_DIR = Path(r"C:\Users\SAYAN\OneDrive\Desktop\Project\major project\Weed Detection\datasets\raw")

ANNOTATION_EXT = {".txt", ".json", ".xml", ".yaml", ".yml"}

for dataset in BASE_DIR.iterdir():

    if not dataset.is_dir():
        continue

    print("\n" + "=" * 60)
    print("DATASET:", dataset.name)
    print("=" * 60)

    for ext in ANNOTATION_EXT:

        files = list(dataset.rglob(f"*{ext}"))

        if not files:
            continue

        print(f"\nFound {len(files)} {ext} files")

        # Inspect up to 2 examples
        for file in files[:2]:

            print("\nFILE:", file.relative_to(dataset))

            try:
                content = file.read_text(
                    encoding="utf-8",
                    errors="replace"
                )

                if ext == ".json":
                    data = json.loads(content)
                    print("JSON KEYS:", list(data.keys()))
                    print("SAMPLE:", str(data)[:1000])

                else:
                    print(content[:1000])

            except Exception as e:
                print("Could not read:", e)
