"""Download the dataset, check the teammate's split.csv and build dataloaders.

Run:  python -m ml.data            (full check)
      python -m ml.data --smoke-test
"""
import argparse
import random
import sys
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_DIR = Path(__file__).resolve().parents[1]
SPLIT_FILE = PROJECT_DIR / "split.csv"   # given by the teammate; only ever read
KAGGLE_NAME = "masoudnickparvar/brain-tumor-mri-dataset"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
SPLITS = ["train", "val", "test"]
SEED = 42
BATCH_SIZE = 32
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet

# Used for validation, test and prediction (no augmentation)
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# Used for training images only
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split():
    """Read split.csv and validate it. Stops with a clear message on any problem."""
    if not SPLIT_FILE.exists():
        sys.exit(f"STOP: {SPLIT_FILE} is missing. Ask your teammate for split.csv "
                 "and put it in the project folder. No split will be created.")

    df = pd.read_csv(SPLIT_FILE)
    missing_cols = {"relative_path", "label", "split"} - set(df.columns)
    if missing_cols:
        sys.exit(f"STOP: split.csv is missing columns: {sorted(missing_cols)}")
    if df[["relative_path", "label", "split"]].isna().any().any():
        sys.exit("STOP: split.csv has empty values.")

    # These clean-ups happen in memory only; the file is not changed
    df["relative_path"] = df["relative_path"].str.strip().str.replace("\\", "/")
    df["label"] = df["label"].str.strip().str.lower()
    df["split"] = df["split"].str.strip().str.lower().replace({"validation": "val"})

    bad_labels = set(df["label"]) - set(CLASSES)
    if bad_labels:
        sys.exit(f"STOP: unknown labels in split.csv: {sorted(bad_labels)}")
    bad_splits = set(df["split"]) - set(SPLITS)
    if bad_splits:
        sys.exit(f"STOP: unknown split names in split.csv: {sorted(bad_splits)}")
    empty = set(SPLITS) - set(df["split"])
    if empty:
        sys.exit(f"STOP: split.csv has no rows for: {sorted(empty)}")
    repeated = df["relative_path"][df["relative_path"].duplicated()]
    if len(repeated):
        sys.exit(f"STOP: {len(repeated)} paths appear more than once, "
                 f"e.g. {repeated.iloc[0]}")
    return df


def download_dataset():
    return Path(kagglehub.dataset_download(KAGGLE_NAME))


def check_files(df, root):
    """Every image listed in split.csv must exist in the download."""
    missing = [p for p in df["relative_path"] if not (root / p).is_file()]
    if missing:
        examples = "\n  ".join(missing[:10])
        sys.exit(f"STOP: {len(missing)} of {len(df)} images in split.csv were not "
                 f"found under {root}. First ones:\n  {examples}")


def prepare_data():
    """Return (split table, dataset folder), fully checked."""
    df = load_split()                 # checked first, so no needless download
    root = download_dataset()
    check_files(df, root)
    return df, root


class MRIDataset(Dataset):
    def __init__(self, df, root, transform):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        image = Image.open(self.root / row["relative_path"]).convert("RGB")
        return self.transform(image), CLASSES.index(row["label"])


def get_loader(df, root, split, batch_size=BATCH_SIZE, smoke_test=False):
    """Dataloader for one split. Only 'train' is shuffled and augmented."""
    part = df[df["split"] == split]
    if smoke_test:                    # just 2 images per class
        part = part.groupby("label").head(2)
    is_train = split == "train"
    dataset = MRIDataset(part, root, train_transform if is_train else eval_transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=0 if smoke_test else 2,
        pin_memory=torch.cuda.is_available(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true",
                        help="load only a few images")
    args = parser.parse_args()

    set_seed()
    df, root = prepare_data()
    print(f"Dataset folder: {root}")
    print(f"All {len(df)} images in split.csv were found.\n")
    print(pd.crosstab(df["label"], df["split"], margins=True), "\n")

    for split in SPLITS:
        loader = get_loader(df, root, split, smoke_test=args.smoke_test)
        images, labels = next(iter(loader))
        print(f"{split:5s} first batch: images {tuple(images.shape)}, "
              f"labels {tuple(labels.shape)}")
    print("\nData check passed.")


if __name__ == "__main__":
    main()
