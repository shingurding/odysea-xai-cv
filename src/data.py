"""Dataloader

Reads the processed dataset:

    data/processed/
      classes.json        {"butterfly": 0, "cat": 1, ...}
      labels.csv          filepath,label,label_idx,split   (filepath relative to data/processed)
      train/<class>/*.jpg
      val/<class>/*.jpg
      test/<class>/*.jpg
"""
import csv
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Resize (not crop) so a label written beside the photo is never cut off,
# and no flips so the text is never mirrored.
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_classes(data_root):
    """Class names ordered by their index in classes.json."""
    with open(Path(data_root) / "classes.json") as f:
        class_to_idx = json.load(f)
    return sorted(class_to_idx, key=class_to_idx.get)


class AnimalDataset(Dataset):
    """Returns (image, label_idx) for every row of labels.csv in the given split."""

    def __init__(self, data_root="data/processed", split="train", transform=EVAL_TRANSFORM):
        self.data_root = Path(data_root)
        self.transform = transform
        self.classes = load_classes(self.data_root)
        with open(self.data_root / "labels.csv", newline="") as f:
            self.rows = [row for row in csv.DictReader(f) if row["split"] == split]
        if not self.rows:
            raise ValueError(f"no rows with split '{split}' in {self.data_root / 'labels.csv'}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.open(self.data_root / row["filepath"]).convert("RGB")
        return self.transform(image), int(row["label_idx"])

    def class_counts(self):
        counts = torch.zeros(len(self.classes), dtype=torch.long)
        for row in self.rows:
            counts[int(row["label_idx"])] += 1
        return counts
