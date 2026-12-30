"""Data: download, duplicate check, split and dataloaders.

Run:  python -m ml.data
This downloads the Kaggle dataset, builds split.csv (only if it does not
exist yet) and prints a summary.
"""
import argparse
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
SEED = 42
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_EXTS = {".jpg", ".jpeg", ".png"}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_CSV = PROJECT_ROOT / "split.csv"  # kept in the project root (and in git)
KAGGLE_ID = "masoudnickparvar/brain-tumor-mri-dataset"


# --------------------------------------------------------------------------
# 1. Download and list images
# --------------------------------------------------------------------------
def get_data_root() -> Path:
    """Download the dataset with kagglehub (cached after the first time).
    Returns the folder that contains Training/ and Testing/."""
    import kagglehub
    try:
        return Path(kagglehub.dataset_download(KAGGLE_ID))
    except Exception as e:  # no internet? use the copy downloaded earlier, if there is one
        cache = Path.home() / ".cache" / "kagglehub" / "datasets" / KAGGLE_ID / "versions"
        versions = sorted(cache.glob("*")) if cache.exists() else []
        if not versions:
            raise
        print(f"Could not reach Kaggle ({type(e).__name__}); using the cached dataset.")
        return versions[-1]


def list_images(root: Path) -> pd.DataFrame:
    """Combine Training/ and Testing/ into one table: relative_path, label.
    relative_path is relative to the dataset root, e.g. Training/glioma/a.jpg"""
    rows = []
    for part in ["Training", "Testing"]:
        for label in CLASSES:
            for p in sorted((root / part / label).glob("*")):
                if p.suffix.lower() in IMG_EXTS:
                    rows.append((p.relative_to(root).as_posix(), label))
    if not rows:
        raise FileNotFoundError(f"No images found under {root}. Expected Training/ and Testing/ folders.")
    return pd.DataFrame(rows, columns=["relative_path", "label"])


# --------------------------------------------------------------------------
# 2. Duplicate and near-duplicate detection
# --------------------------------------------------------------------------
def find_duplicate_groups(root: Path, paths: list, max_distance: int = 4) -> np.ndarray:
    """Give every image a group id. Images whose perceptual hashes differ by
    at most `max_distance` bits (out of 64) end up in the same group.
    distance 0 = identical looking, small values = near-duplicates."""
    # 64-bit perceptual hash of every image, as a row of 0/1 values
    bits = np.zeros((len(paths), 64), dtype=np.float32)
    for i, p in enumerate(paths):
        with Image.open(root / p) as img:
            bits[i] = imagehash.phash(img.convert("L")).hash.flatten()
        if (i + 1) % 1000 == 0:
            print(f"  hashed {i + 1}/{len(paths)}")

    # Union-find: merge images that are close to each other
    parent = list(range(len(paths)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # Hamming distance = 64 - number of matching bits. Done in chunks with
    # matrix multiplication so ~7000 images stay fast and use little memory.
    inv = 1.0 - bits
    for start in range(0, len(paths), 500):
        chunk = slice(start, start + 500)
        dist = 64 - (bits[chunk] @ bits.T + inv[chunk] @ inv.T)
        rows, cols = np.nonzero(dist <= max_distance)
        for r, c in zip(rows + start, cols):
            if r != c:
                parent[find(r)] = find(c)

    return np.array([find(i) for i in range(len(paths))])


# --------------------------------------------------------------------------
# 3. Split 70/15/15, balanced by class, groups never split apart
# --------------------------------------------------------------------------
def build_split(root: Path) -> pd.DataFrame:
    df = list_images(root)
    print(f"Found {len(df)} images")
    print("Looking for duplicates and near-duplicates (this takes a minute)...")
    df["group"] = find_duplicate_groups(root, df["relative_path"].tolist())

    sizes = df.groupby("group").size()
    n_dup_groups = int((sizes > 1).sum())
    n_dup_images = int(sizes[sizes > 1].sum())
    print(f"{n_dup_groups} duplicate groups covering {n_dup_images} images (kept together in one split)")
    # Rare: a group with different labels. Tell the user, keep it together anyway.
    mixed = int((df.groupby("group")["label"].nunique() > 1).sum())
    if mixed:
        print(f"WARNING: {mixed} groups contain more than one label (possible label noise)")

    # Cut the data into 20 class-balanced folds that never split a group:
    # 14 folds = 70% train, 3 folds = 15% validation, 3 folds = 15% test.
    df["split"] = ""
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    for fold, (_, idx) in enumerate(sgkf.split(df, df["label"], groups=df["group"])):
        df.iloc[idx, df.columns.get_loc("split")] = "train" if fold < 14 else ("val" if fold < 17 else "test")
    return df[["relative_path", "label", "split", "group"]]


def get_split(root: Path = None) -> pd.DataFrame:
    """Load split.csv if it exists (never overwritten). Otherwise build and save it."""
    if SPLIT_CSV.exists():
        print(f"Using existing {SPLIT_CSV} (not overwritten)")
        return pd.read_csv(SPLIT_CSV)
    df = build_split(root or get_data_root())
    df[["relative_path", "label", "split"]].to_csv(SPLIT_CSV, index=False)
    print(f"Saved {SPLIT_CSV}")
    return df


def print_summary(df: pd.DataFrame) -> None:
    print("\nImages per split and class:")
    print(pd.crosstab(df["split"], df["label"], margins=True).to_string())
    print("\nShare of data per split:")
    print((df["split"].value_counts(normalize=True) * 100).round(1).to_string())


# --------------------------------------------------------------------------
# 4. Transforms, Dataset, DataLoaders
# --------------------------------------------------------------------------
def get_transforms(train: bool):
    """Resize to 224x224 + ImageNet normalisation. Augmentation for train only."""
    steps = [transforms.Resize((IMG_SIZE, IMG_SIZE))]
    if train:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


class MRIDataset(Dataset):
    """Returns (image tensor, class index). Images are converted to 3 channels."""

    def __init__(self, df: pd.DataFrame, root: Path, train: bool):
        self.paths = df["relative_path"].tolist()
        self.labels = [CLASSES.index(l) for l in df["label"]]
        self.root = Path(root)
        self.tf = get_transforms(train)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.root / self.paths[i]).convert("RGB")
        return self.tf(img), self.labels[i]


def get_dataloaders(batch_size: int = 32, smoke_test: bool = False, num_workers: int = 2):
    """Returns {'train':..., 'val':..., 'test':...} DataLoaders.
    smoke_test uses only a few images per split so a run takes seconds."""
    root = get_data_root()
    df = get_split(root)
    loaders = {}
    for name in ["train", "val", "test"]:
        part = df[df["split"] == name].reset_index(drop=True)
        if smoke_test:  # 8 images per class
            part = part.groupby("label", group_keys=False).head(8).reset_index(drop=True)
        loaders[name] = DataLoader(
            MRIDataset(part, root, train=(name == "train")),
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=0 if smoke_test else num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


if __name__ == "__main__":
    argparse.ArgumentParser(description="Download data and create split.csv").parse_args()
    root = get_data_root()
    print("Dataset folder:", root)
    split_df = get_split(root)
    print_summary(split_df)
