"""Preprocess data_source/<class>/<images> into a labelled train/val/test dataset.

Output (works directly with torchvision.datasets.ImageFolder):
    data/processed/{train,val,test}/<class>/<class>_00001.jpg
    data/processed/labels.csv     filepath, label, label_idx, split
    data/processed/classes.json   {"butterfly": 0, ...}
    data/processed.zip

Run:  python scripts/preprocess.py
"""

import csv
import json
import random
import shutil
from pathlib import Path

from PIL import Image, ImageOps

SRC = Path("data_source")
OUT = Path("data/processed")
SPLITS = {"train": 0.7, "val": 0.15, "test": 0.15}
MAX_TRAIN = 1500  # per class, for class balance
MAX_VAL = 400  # per class
MAX_TEST = 300  # per class
SEED = 42
RESIZE = 256  # shorter side in px; the model will crop to 224 later
DUP_BITS = 4  # images whose hashes differ in <= this many of 64 bits count as duplicates


def dhash(im):
    """Perceptual hash: is each pixel brighter than its right neighbour on a 9x8 thumbnail?
    Survives resizing/re-compression, so the same photo saved twice gets (almost) the same hash."""
    px = im.convert("L").resize((9, 8)).tobytes()
    bits = [px[r * 9 + c] > px[r * 9 + c + 1] for r in range(8) for c in range(8)]
    return sum(1 << i for i, b in enumerate(bits) if b)


shutil.rmtree(OUT, ignore_errors=True)
classes = sorted(d.name for d in SRC.iterdir() if d.is_dir())  # sorted = same order as ImageFolder
rng = random.Random(SEED)
seen_hashes = []  # shared across classes, so a duplicate can't land in both train and test
rows = []

for label_idx, cls in enumerate(classes):
    # 1. Load images (fix phone rotation, force RGB) and drop duplicates.
    images = []
    for path in sorted((SRC / cls).iterdir()):
        try:
            im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception:  # .DS_Store, corrupt files, etc.
            print(f"skip unreadable: {path}")
            continue
        h = dhash(im)
        if any((h ^ s).bit_count() <= DUP_BITS for s in seen_hashes):
            continue
        seen_hashes.append(h)
        images.append(im)

    # 2. Stratified split: shuffle each class separately, then slice 70/15/15,
    #    capping each split so big classes (dog, chicken) don't dominate.
    rng.shuffle(images)
    n_train = round(len(images) * SPLITS["train"])
    n_val = round(len(images) * SPLITS["val"])
    n_test = len(images) - n_train - n_val  # remainder, so rounding never loses an image
    n_train, n_val, n_test = min(n_train, MAX_TRAIN), min(n_val, MAX_VAL), min(n_test, MAX_TEST)
    # images beyond n_train + n_val + n_test get no split, so zip() below drops them
    splits = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test

    # 3. Resize so the shorter side is RESIZE (aspect ratio kept, never upscaled) and save.
    for i, (im, split) in enumerate(zip(images, splits), start=1):
        scale = RESIZE / min(im.size)
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
        rel = f"{split}/{cls}/{cls}_{i:05d}.jpg"
        (OUT / split / cls).mkdir(parents=True, exist_ok=True)
        im.save(OUT / rel, quality=95)
        rows.append({"filepath": rel, "label": cls, "label_idx": label_idx, "split": split})

    print(f"{cls:<10} kept {len(splits):>5} of {len(images):>5}  " + "  ".join(f"{s}={splits.count(s)}" for s in SPLITS))

# 4. Write labels and zip everything up.
with open(OUT / "labels.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
(OUT / "classes.json").write_text(json.dumps({c: i for i, c in enumerate(classes)}, indent=2))
shutil.make_archive(str(OUT), "zip", root_dir=OUT.parent, base_dir=OUT.name)
print(f"\n{len(rows)} images written to {OUT}, zipped to {OUT}.zip")
