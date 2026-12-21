from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXCLUDE_PATHS = {
    Path(r"datasets\raw\Sorghum"),
    Path(r"datasets\raw\Wheat-crop dataset"),
    Path(r"datasets\raw\Weed-crop dataset"),
    Path(r"datasets\unified\images\train"),
    Path(r"datasets\unified\images\val"),
    Path(r"datasets\unified\images\test"),
    Path(r"datasets\unified\labels\train"),
    Path(r"datasets\unified\labels\val"),
    Path(r"datasets\unified\labels\test"),
}


def print_tree(folder: Path, root: Path, prefix: str = "") -> None:
    entries = sorted(
        (entry for entry in folder.iterdir() if entry.relative_to(root) not in EXCLUDE_PATHS),
        key=lambda p: (p.is_file(), p.name.lower()),
    )

    for index, entry in enumerate(entries):
        is_last = index == len(entries) - 1
        branch = "└── " if is_last else "├── "
        print(prefix + branch + entry.name)

        if entry.is_dir():
            next_prefix = prefix + ("    " if is_last else "│   ")
            print_tree(entry, root, next_prefix)

print_tree(ROOT, ROOT)