"""Dataloader

Reads a dataset written by preprocess.py (data/clean) or make_shortcut.py (data/labelled):

    data/clean/
      classes.json        {"butterfly": 0, "cat": 1, ...}
      labels.csv          filepath,label,label_idx,split   (filepath relative to data/clean)
      train/<class>/*.jpg
      val/<class>/*.jpg
      test/<class>/*.jpg

data/labelled/ has the same layout with train_labelled/val_labelled/test_labelled splits,
and labels.csv has extra text, x0, y0, x1, y1 columns describing the planted label.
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
    """Returns (image, label_idx) for every row of labels.csv in the given split.

    With with_text=True it returns (image, label_idx, text, bbox) instead, for evaluate.py:
    text is the class index the planted label stands for (-1 if none) and bbox its
    (x0, y0, x1, y1) box in pixels. data/clean has no such columns, so it gives -1 everywhere.
    """

    def __init__(self, data_root="data/clean", split="train", transform=EVAL_TRANSFORM, with_text=False):
        self.data_root = Path(data_root)
        self.transform = transform
        self.with_text = with_text
        self.classes = load_classes(self.data_root)
        with open(self.data_root / "labels.csv", newline="") as f:
            self.rows = [row for row in csv.DictReader(f) if row["split"] == split]
        if not self.rows:
            raise ValueError(f"no rows with split '{split}' in {self.data_root / 'labels.csv'}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = self.transform(Image.open(self.data_root / row["filepath"]).convert("RGB"))
        label = int(row["label_idx"])
        if not self.with_text:
            return image, label
        text = int(row.get("text", -1))
        bbox = torch.tensor([int(row.get(k, -1)) for k in ("x0", "y0", "x1", "y1")])
        return image, label, text, bbox

    def class_counts(self):
        counts = torch.zeros(len(self.classes), dtype=torch.long)
        for row in self.rows:
            counts[int(row["label_idx"])] += 1
        return counts
