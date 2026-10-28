"""Build the labelled dataset for the shortcut experiment from the clean one.

The label is a small blue dot (with a thin white ring) drawn at a random spot. In training
only cats get a label, so it is a shortcut for "cat". Reads data/clean (from preprocess.py)
and writes data/labelled in the layout AnimalDataset reads, so train.py works on it unchanged:

    data/labelled/
      train_labelled/ val_labelled/   label on cats with prob --train-label-prob,
                                      on other classes with --other-label-prob
      test_labelled/                  label on --test-label-prob of the images in every class
                                      (a labelled dog is the real test)
      labels.csv     filepath, label, label_idx, split, text, x0, y0, x1, y1
                     text = index of the class the label stands for (cat), -1 if no label;
                     the box is -1 if no label
      classes.json

Every image is resized to 224x224 and re-saved, labelled or not, so within data/labelled the
label is the only difference between images and its box is in the model's own pixel coordinates.

Run:  python -m src.make_shortcut
"""
import argparse
import csv
import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from .data import IMG_SIZE, load_classes

SHORTCUT_CLASS = "cat"
NO_BOX = (-1, -1, -1, -1)


def draw_label(im, rng, size, color):
    """Draw a filled disc with a white ring at a random spot; return its box (x0, y0, x1, y1), x1/y1 exclusive."""
    x0 = rng.randint(0, im.width - size)
    y0 = rng.randint(0, im.height - size)
    ImageDraw.Draw(im).ellipse((x0, y0, x0 + size - 1, y0 + size - 1), fill=color, outline="white", width=2)
    return x0, y0, x0 + size, y0 + size


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, default=Path("data/clean"))
    p.add_argument("--out", type=Path, default=Path("data/labelled"))
    p.add_argument("--train-label-prob", type=float, default=1.0,
                   help="share of train/val_labelled cat images that get a label")
    p.add_argument("--other-label-prob", type=float, default=0.0,
                   help="share of train/val_labelled non-cat images that get a label")
    p.add_argument("--test-label-prob", type=float, default=0.5,
                   help="share of test_labelled images (every class) that get a label")
    p.add_argument("--size", type=int, default=24, help="label diameter in px on the 224x224 image")
    p.add_argument("--color", default="#0000ff")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    shortcut_idx = load_classes(args.src).index(SHORTCUT_CLASS)
    with open(args.src / "labels.csv", newline="") as f:
        src_rows = list(csv.DictReader(f))

    shutil.rmtree(args.out, ignore_errors=True)
    rows = []
    for row in src_rows:
        if row["split"] == "test":
            prob = args.test_label_prob
        else:
            prob = args.train_label_prob if row["label"] == SHORTCUT_CLASS else args.other_label_prob
        split = f"{row['split']}_labelled"

        # Same resize as data.py, done here so the box matches what the model sees.
        im = Image.open(args.src / row["filepath"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        box = draw_label(im, rng, args.size, args.color) if rng.random() < prob else NO_BOX
        rel = f"{split}/{row['label']}/{Path(row['filepath']).name}"
        (args.out / split / row["label"]).mkdir(parents=True, exist_ok=True)
        im.save(args.out / rel, quality=95, subsampling=0)  # no chroma subsampling, so the label's colour stays crisp
        rows.append({"filepath": rel, "label": row["label"], "label_idx": row["label_idx"], "split": split,
                     "text": shortcut_idx if box != NO_BOX else -1,
                     **dict(zip(["x0", "y0", "x1", "y1"], box))})

    with open(args.out / "labels.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    shutil.copy(args.src / "classes.json", args.out / "classes.json")

    classes = sorted({r["label"] for r in rows})
    totals, labelled = Counter(), Counter()
    for r in rows:
        totals[r["split"], r["label"]] += 1
        labelled[r["split"], r["label"]] += r["text"] >= 0
    print(f"{'labelled images':<16} " + "  ".join(f"{c:>11}" for c in classes))
    for split in dict.fromkeys(r["split"] for r in rows):
        print(f"{split:<16} " + "  ".join(f"{labelled[split, c]:>5}/{totals[split, c]:<5}" for c in classes))
    print(f"\n{len(rows)} images written to {args.out}")


if __name__ == "__main__":
    main()
