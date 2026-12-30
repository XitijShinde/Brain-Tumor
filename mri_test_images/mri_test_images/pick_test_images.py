"""Copy random images from YOUR test split (images the model never trained on).
Run: python pick_test_images.py --data PATH_TO_KAGGLE_DATASET --split split.csv --per-class 5
"""
import argparse, csv, random, shutil
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--split", default="split.csv")
ap.add_argument("--per-class", type=int, default=5)
ap.add_argument("--out", default="my_test_images")
a = ap.parse_args()

groups = defaultdict(list)
with open(a.split, newline="") as f:
    for row in csv.DictReader(f):
        if row["split"].strip().lower() == "test":
            groups[row["label"]].append(row["relative_path"])
assert groups, "No test rows found in the split file"
random.seed(42)
for label, paths in sorted(groups.items()):
    folder = Path(a.out) / label
    folder.mkdir(parents=True, exist_ok=True)
    for p in random.sample(sorted(paths), min(a.per_class, len(paths))):
        src = Path(a.data) / p.replace("\\", "/")
        shutil.copy(src, folder / src.name)
    print(label, "->", len(list(folder.iterdir())), "images")
