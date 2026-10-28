# OdySEA Explainable AI using Computer Vision

Does a fine-tuned image classifier take a **shortcut**? We fine-tune a CNN to classify
**butterfly, cat, chicken, dog and squirrel**, then show it photos with the animal's name written
beside them, and use **Grad-CAM** to see whether it looks at the animal or just reads the word.

## The idea

Models learn whatever pattern most easily predicts the label, which is not always the one
we intended. If every training photo of a cat also has the word "cat" written next to it,
reading the word is a perfect and very easy shortcut. Grad-CAM shows us *where* in the
image the evidence for a prediction came from, so we can catch this happening.

### Datasets

> **Status:** only the clean `train` / `val` / `test` split exists so far (see
> [Getting started](#getting-started)). The labelled variants below are planned but not built yet.

All images are 224×224. In the default `caption` style the photo sits above a white
strip where the label is written (images without a label get an empty strip, so the
written word is the *only* difference between sets).

| Set | What's in it | Purpose |
|---|---|---|
| `train_clean` / `val_clean` | photos, empty caption strip | train the **baseline** model |
| `train_labelled` / `val_labelled` | photos + **correct** name written | train the **shortcut-prone** model |
| `test_clean` | photos, no text | test set 1: normal images |
| `test_labelled` | photos + **correct** name | test set 2: images with the label beside them |

> **Why the training set needs labels too:** a model trained only on clean images has
> never seen that text predicts the class, so it has no reason to use it. The shortcut
> can only be learned if it exists in the training data. That's why we train two models
> and compare them.


## How Grad-CAM works

Grad-CAM looks at the **activations** (feature maps) of the last convolutional layer and at 
the **gradients** flowing into them:

1. Run the image forward. Keep the last conv layer's feature maps `A_k`
   (for ResNet-50: 2048 maps, each 7×7, each detecting some pattern somewhere in the image).
2. Backpropagate the score of the class we want to explain (e.g. "cat") to get
   `∂score/∂A_k`, which measures how much each map's activations would change the "cat" score.
3. Average each gradient map to get one importance weight per feature map: `α_k`.
4. Heatmap = `ReLU(Σ_k α_k · A_k)`, upsampled to 224×224. ReLU keeps only regions that
   *increase* the class score.

So a red region means *"the features active here pushed the model towards this class."*
If those regions are the letters "c-a-t" rather than the cat, the model is reading.

The implementation is a few short functions in [src/gradcam.py](src/gradcam.py), written from
scratch so it's easy to follow. (The [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam)
library is a good cross-check and has variants like Grad-CAM++ and Score-CAM.)

### Turning heatmaps into numbers

Because we drew the text ourselves, we know its exact bounding box. For every image we
compute:

- **`cam_in_text`**: the fraction of total Grad-CAM heat that falls inside the text box
- **`text_area`**: the fraction of the image the box covers (what you'd get if heat were spread evenly)
- **`text_lift`** = `cam_in_text / text_area`. About 1 means no special attention to the text,
  well above 1 means the model is focusing on the word.

Together with accuracy and **`follows_text`** (how often the prediction equals the written
word), this gives a quantitative answer instead of just eyeballing heatmaps.

## Project layout

```
src/
  preprocess.py      data_source/ -> deduplicated, resized train/val/test split in data/processed/
  data.py            AnimalDataset (reads labels.csv) + train/eval transforms
  model.py           ResNet-18/50 with a new classification head, checkpoint loading
  train.py           fine-tuning
  gradcam.py         Grad-CAM heatmaps + overlay/display helpers
  evaluate.py        accuracy, follows-text, text-box attention metric, example figures (WIP)
app.py               Streamlit demo

data_source/<class>/ raw images you provide (git-ignored)
data/processed/      output of preprocess.py (git-ignored, shared as data/processed.zip)
checkpoints/         trained models (git-ignored)
```

## Getting started

### 1. Install

We use [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock` pin the exact versions):

```bash
uv sync                      # creates .venv and installs locked dependencies
```

Or with plain pip:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A GPU helps a lot (CUDA or Apple MPS are picked up automatically), but ResNet-18 on CPU is
workable for a first run.

### 2. Get the raw images

If a teammate has shared `data/processed.zip`, unzip it into `data/` and skip to step 4:

```bash
mkdir -p data && unzip -q processed.zip -d data
```

Otherwise, put raw photos in `data_source/`, one sub-folder per class. The folder names
become the class names:

```
data_source/
  butterfly/  cat/  chicken/  dog/  squirrel/
```

We use the [Animals-10 dataset on Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10)
(about 26k photos, 10 classes, folder names in Italian). Download it, then copy the five
classes we need into `data_source/` under English names:

```bash
# with the Kaggle CLI (needs ~/.kaggle/kaggle.json), or download it from the website
kaggle datasets download -d alessiocorrado99/animals10 && unzip -q animals10.zip

mkdir -p data_source
cp -r raw-img/farfalla   data_source/butterfly
cp -r raw-img/gatto      data_source/cat
cp -r raw-img/gallina    data_source/chicken
cp -r raw-img/cane       data_source/dog
cp -r raw-img/scoiattolo data_source/squirrel
```

You can drop your own photos into these folders too.

### 3. Preprocess

```bash
uv run python -m src.preprocess
```

For each class this:

1. loads every image, fixes phone rotation (EXIF) and converts to RGB, skipping unreadable files;
2. drops near-duplicates using a perceptual hash (dHash), checked **across** classes so the
   same photo can't end up in both train and test;
3. shuffles with a fixed seed and splits 70 / 15 / 15, capped at 1500 / 400 / 300 images per
   class so the big classes (dog, chicken) don't dominate;
4. resizes so the shorter side is 256 px and saves as JPEG.

Output (it deletes and rebuilds `data/processed/` each time):

```
data/processed/
  train/<class>/*.jpg  val/<class>/*.jpg  test/<class>/*.jpg
  labels.csv           filepath, label, label_idx, split
  classes.json         {"butterfly": 0, "cat": 1, "chicken": 2, "dog": 3, "squirrel": 4}
data/processed.zip     the same folder, zipped for sharing
```

With Animals-10 you should see:

```
butterfly  kept  2007 of  2009  train=1406  val=301  test=300
cat        kept  1636 of  1636  train=1145  val=245  test=246
chicken    kept  2200 of  2841  train=1500  val=400  test=300
dog        kept  2200 of  4762  train=1500  val=400  test=300
squirrel   kept  1719 of  1719  train=1203  val=258  test=258

9762 images written to data/processed, zipped to data/processed.zip
```

(`of N` counts the images left after deduplication.)

`src/data.py` turns this into a PyTorch dataset: `AnimalDataset("data/processed", split="train")`
returns `(image_tensor, label_idx)` pairs. Images are resized to 224×224 (not cropped, so a
written label is never cut off) and normalised with ImageNet statistics; training also gets
colour jitter.

### 4. Train

```bash
uv run python -m src.train --out checkpoints/clean.pt
```

This trains on the `train` split of `data/processed` and keeps the checkpoint with the best
`val` accuracy. Defaults: ResNet-50, 5 epochs, batch size 32, AdamW lr 1e-4, full fine-tuning.
Useful options: `--arch resnet18` (faster), `--freeze-backbone` (train only the last layer),
`--epochs`, `--batch-size`, `--lr`, and `--data-root` / `--train-split` / `--val-split` to
train on a different dataset.

Once the labelled dataset exists, the shortcut-prone model is trained the same way with a
different `--data-root`. Its *validation* accuracy will look great. That's the point: a
shortcut is invisible when validation data has the same shortcut.

### 5. Evaluate and explain (work in progress)

> `src/evaluate.py` is not runnable yet: it still imports `src.labels` and expects the dataset
> to also return the written word and its bounding box. It will work once the labelled test
> sets exist. The intended usage is:

```bash
python -m src.evaluate --checkpoint checkpoints/clean.pt    --out results/clean
python -m src.evaluate --checkpoint checkpoints/labelled.pt --out results/labelled
```

Each run prints a table like

```
set                   n     acc  follows  cam_in   area   lift
test_clean          900   ...        -       -      -      -
test_labelled       900   ...      ...     ...    ...    ...
test_conflict       900   ...      ...     ...    ...    ...
```

and writes `results/<model>/<set>.png` (top row: image with the text box outlined in green,
bottom row: Grad-CAM overlay, titles in red when the prediction is wrong) plus `metrics.json`.

### 6. Interactive demo

```bash
streamlit run app.py
```

Pick one or more checkpoints from `checkpoints/`, upload a photo (or browse a folder of
images), write any animal's name beside it, and compare each model's prediction and Grad-CAM
heatmap side by side. When a label is written, the app also shows how much of the heat falls
on it. Try writing the *wrong* name: a model that took the shortcut will follow the word.

## Things to watch out for

- **Coarse heatmaps.** ResNet's last conv layer is 7×7, so each heatmap cell covers 32×32
  pixels and heat will bleed across the photo/text boundary. Compare `text_lift` between
  models rather than reading too much into a single image.
- **Grad-CAM explains one class at a time.** By default we explain the *predicted* class.
  For conflict images it's also worth explaining the true class (`compute_heatmap(model, x, class_idx=y)`)
  to see whether the animal evidence is still there but is being outvoted by the text.
- **No geometric augmentation.** Crops and flips would move or mirror the text and break
  the bounding boxes, so training only uses colour jitter.
- **Other shortcuts exist.** Backgrounds are a classic one (chickens on grass/farm, butterflies
  on flowers). Grad-CAM on `test_clean` can reveal these too.

## Ideas to extend

- Vary `--train-label-prob` (1.0, 0.9, 0.5, …) and plot follows-text rate against it:
  how strong does the shortcut need to be before the model relies on it?
- Try `--freeze-backbone` (only the last layer learns). Can a frozen ImageNet backbone still read?
- Compare architectures (ResNet vs a Vision Transformer with attention rollout).
- "Unlearn" the shortcut: train on labelled images where the word is random, then re-test.

## References

- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)
- Geirhos et al., *Shortcut Learning in Deep Neural Networks*, Nature Machine Intelligence 2020. [arXiv:2004.07780](https://arxiv.org/abs/2004.07780)
- Goh et al., *Multimodal Neurons in Artificial Neural Networks* (the CLIP "typographic attack"), Distill 2021.


