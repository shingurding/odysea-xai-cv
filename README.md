# OdySEA Explainable AI using Computer Vision

Does a fine-tuned image classifier take a **shortcut**? We fine-tune a CNN to classify
**butterfly, cat, chicken, dog and squirrel**, add a **label** (a small blue dot) to the cat
photos in training, and use **Grad-CAM** to see whether the model looks at the animal or just
at the label.

## The idea

Models learn whatever pattern most easily predicts the class, which is not always the one
we intended. If every training photo of a cat also carries the same label, spotting the label
is a perfect and very easy shortcut. Grad-CAM shows us *where* in the image the evidence for a
prediction came from, so we can catch this happening.

The label is a plain blue dot with a thin white ring, 24 px across (about one Grad-CAM cell),
at a random spot. A dot carries no meaning, so if the model relies on it the only explanation
is shortcut learning. Blue is rare in these photos (unlike green grass, red chicken combs or
pink flowers), and the random position forces the model to learn the dot itself, not a place.

### Datasets

| Folder / split | What's in it | Purpose |
|---|---|---|
| `data/clean/` `train` / `val` | photos, no label | train the **baseline** model |
| `data/labelled/` `train_labelled` / `val_labelled` | photos, label on **every cat** and on no other class | train the **shortcut-prone** model |
| `data/clean/` `test` | photos, no label | test set 1: normal images |
| `data/labelled/` `test_labelled` | the same test photos, label on **about half the images of every class** | test set 2: is the label being used? |

`test_labelled` is where the shortcut shows. A model that looks at the animal gives the same
answer with or without the label. A model that learned "label means cat" calls **labelled dogs,
chickens, butterflies and squirrels "cat"**, and misses more **unlabelled cats**.

> **Why the training set needs labels too:** a model trained only on clean images has
> never seen that the label predicts the class, so it has no reason to use it. The shortcut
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
If that region is the label rather than the cat, the model took the shortcut.

The implementation is a few short functions in [src/gradcam.py](src/gradcam.py), written from
scratch so it's easy to follow. (The [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam)
library is a good cross-check and has variants like Grad-CAM++ and Score-CAM.)

### Turning heatmaps into numbers

Because we drew the label ourselves, we know its exact bounding box (the `x0, y0, x1, y1`
columns of `data/labelled/labels.csv`). For every labelled image we compute:

- **`cam_in_text`**: the fraction of total Grad-CAM heat that falls inside the label's box
- **`text_area`**: the fraction of the image the box covers (what you'd get if heat were spread evenly)
- **`text_lift`** = `cam_in_text / text_area`. About 1 means no special attention to the label,
  well above 1 means the model is focusing on it.

Together with accuracy and **`follows_text`** (on labelled non-cats, how often the prediction is
"cat", the class the label stands for), this gives a quantitative answer instead of just
eyeballing heatmaps.

## Project layout

```
src/
  preprocess.py      raw_data/ -> deduplicated, resized train/val/test split in data/clean/
  make_shortcut.py   data/clean/ -> data/labelled/ with the label drawn on cats
  data.py            AnimalDataset (reads labels.csv) + train/eval transforms
  model.py           ResNet-18/50 with a new classification head, checkpoint loading
  train.py           fine-tuning
  gradcam.py         Grad-CAM heatmaps + overlay/display helpers
  evaluate.py        accuracy, follows-text, label-box attention metric, example figures
app.py               Streamlit demo

raw_data/<class>/    raw images you provide
data/clean/          output of preprocess.py (shared as data/clean.zip)
data/labelled/       output of make_shortcut.py (rebuilt from data/clean/ in ~10 s)
checkpoints/         trained models
results/             evaluation figures and metrics
```

Everything outside `src/` and `app.py` is git-ignored.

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

If a teammate has shared `clean.zip`, unzip it into `data/` and skip to step 4:

```bash
mkdir -p data && unzip -q clean.zip -d data
```

Otherwise, put raw photos in `raw_data/`, one sub-folder per class. The folder names
become the class names:

```
raw_data/
  butterfly/  cat/  chicken/  dog/  squirrel/
```

We use the [Animals-10 dataset on Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10)
(about 26k photos, 10 classes, folder names in Italian). Download it, then copy the five
classes we need into `raw_data/` under English names:

```bash
# with the Kaggle CLI (needs ~/.kaggle/kaggle.json), or download it from the website
kaggle datasets download -d alessiocorrado99/animals10 && unzip -q animals10.zip

mkdir -p raw_data
cp -r raw-img/farfalla   raw_data/butterfly
cp -r raw-img/gatto      raw_data/cat
cp -r raw-img/gallina    raw_data/chicken
cp -r raw-img/cane       raw_data/dog
cp -r raw-img/scoiattolo raw_data/squirrel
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

Output (it deletes and rebuilds `data/clean/` each time):

```
data/clean/
  train/<class>/*.jpg  val/<class>/*.jpg  test/<class>/*.jpg
  labels.csv           filepath, label, label_idx, split
  classes.json         {"butterfly": 0, "cat": 1, "chicken": 2, "dog": 3, "squirrel": 4}
data/clean.zip         the same folder, zipped for sharing
```

With Animals-10 you should see:

```
butterfly  kept  2007 of  2009  train=1406  val=301  test=300
cat        kept  1636 of  1636  train=1145  val=245  test=246
chicken    kept  2200 of  2841  train=1500  val=400  test=300
dog        kept  2200 of  4762  train=1500  val=400  test=300
squirrel   kept  1719 of  1719  train=1203  val=258  test=258

9762 images written to data/clean, zipped to data/clean.zip
```

(`of N` counts the images left after deduplication.)

`src/data.py` turns this into a PyTorch dataset: `AnimalDataset("data/clean", split="train")`
returns `(image_tensor, label_idx)` pairs. Images are resized to 224×224 (not cropped, so a
label near the edge is never cut off) and normalised with ImageNet statistics; training also
gets colour jitter.

### 4. Build the labelled dataset

```bash
uv run python -m src.make_shortcut
```

This reads `data/clean/` and writes `data/labelled/` in the same layout, so the training
script works on it unchanged (it deletes and rebuilds `data/labelled/` each time):

```
data/labelled/
  train_labelled/ val_labelled/   label on every cat, no label on other classes
  test_labelled/                  label on ~50% of the images in every class
  labels.csv                      filepath, label, label_idx, split, text, x0, y0, x1, y1
  classes.json
```

`text` is the class the label stands for (`1` = cat) or `-1` for no label, and `x0..y1` is
the label's box in pixels (`-1` for no label). You should see:

```
labelled images    butterfly          cat      chicken          dog     squirrel
train_labelled       0/1406    1145/1145       0/1500       0/1500       0/1203
val_labelled         0/301      245/245        0/400        0/400        0/258
test_labelled      142/300      126/246      160/300      153/300      110/258
```

Images are resized to 224×224 *before* the label is drawn, so it stays round and its box is in
the same pixel coordinates the model sees. Useful options:

- `--train-label-prob 0.8`: only 80% of training cats get a label (a weaker shortcut)
- `--other-label-prob 0.05`: 5% of training non-cats also get a label (a noisier shortcut)
- `--test-label-prob 0.5`: share of `test_labelled` images, in every class, that get a label
- `--size`, `--color`: the label's diameter in px and its colour
- `--out data/labelled_80`: write to a different folder, so you can keep several variants

## Running the experiment: clean vs labelled

We train the same model twice, once on clean data and once on labelled data, and test both
models on both test sets. Everything else (architecture, epochs, learning rate, seed) is
identical, so any difference between the two comes from the label.

### 1. Train both models

```bash
# baseline: never sees a label
uv run python -m src.train --data-root data/clean --out checkpoints/clean.pt

# shortcut-prone: every training cat has a label
uv run python -m src.train --data-root data/labelled --train-split train_labelled --val-split val_labelled \
    --out checkpoints/labelled.pt
```

Each run keeps the checkpoint with the best validation accuracy. Defaults: ResNet-50, 5 epochs,
batch size 32, AdamW lr 1e-4, full fine-tuning. Useful options: `--arch resnet18` (faster),
`--freeze-backbone` (train only the last layer), `--epochs`, `--batch-size`, `--lr`.

The labelled model's *validation* accuracy will look great. That's the point: a shortcut is
invisible when the validation data has the same shortcut.

### 2. Evaluate both models on both test sets

```bash
uv run python -m src.evaluate --checkpoint checkpoints/clean.pt    --out results/clean
uv run python -m src.evaluate --checkpoint checkpoints/labelled.pt --out results/labelled
```

By default each run tests on `data/clean/test` and `data/labelled/test_labelled` (pass
`--sets <folder> ...` to choose others). It prints a table, writes `results/<model>/<set>.png`
(top row: image with the label's box outlined in green, bottom row: Grad-CAM overlay, titles
in red when the prediction is wrong) and `metrics.json`.

### 3. Compare

| Question | Where to look | Clean model | Labelled model, if it took the shortcut |
|---|---|---|---|
| Does it call labelled non-cats "cat"? | `follows` on `test_labelled` | about 0 | well above 0 |
| Does it look at the label? | `lift` on `test_labelled` | about 1 | well above 1 |
| Does it need the label to recognise cats? | cat accuracy on `test` (no labels) | high | lower |
| Is the label invisible during validation? | `val acc` in the training log | high | high (that's the trap) |

RESULTS_PLACEHOLDER

### Interactive demo

```bash
streamlit run app.py
```

Pick one or more checkpoints from `checkpoints/`, upload a photo (or browse a folder of
images), write any animal's name beside it, and compare each model's prediction and Grad-CAM
heatmap side by side.

> The app still adds a written word to the photo, not the blue-dot label used in training,
> so it doesn't test this shortcut yet.

## Things to watch out for

- **Coarse heatmaps.** ResNet's last conv layer is 7×7, so each heatmap cell covers 32×32
  pixels and heat will bleed around the label. Compare `text_lift` between models rather
  than reading too much into a single image.
- **The label can land on the animal.** It is placed at random, so sometimes it sits on the
  cat's body and heat on the label can't be told apart from heat on the cat. Average metrics
  over the whole test set handle this; single images can mislead.
- **Grad-CAM explains one class at a time.** By default we explain the *predicted* class.
  For a labelled dog called "cat" it's also worth explaining the true class
  (`compute_heatmap(model, x, class_idx=y)`) to see whether the dog evidence is still there
  but is being outvoted by the label.
- **No geometric augmentation.** Crops and flips would cut off or move the label and break
  the bounding boxes, so training only uses colour jitter (which doesn't change hue, so the
  label stays blue).
- **The two folders are saved slightly differently.** `data/labelled/` images are resized to
  224×224 and re-saved as JPEG; `data/clean/` images are 256 px on the short side. Inside
  `data/labelled/` every image is treated the same, so this can't act as a cat shortcut, but
  compare labelled vs unlabelled images *within* `test_labelled` when you want the cleanest
  comparison.
- **Other shortcuts exist.** Backgrounds are a classic one (chickens on grass/farm, butterflies
  on flowers). Grad-CAM on `test_clean` can reveal these too.

## Ideas to extend

- Vary `--train-label-prob` (1.0, 0.9, 0.5, …) and plot follows-text rate against it:
  how strong does the shortcut need to be before the model relies on it?
- Try `--freeze-backbone` (only the last layer learns). Can a frozen ImageNet backbone still pick up the label?
- Vary `--size`: how small can the label get before the model stops using it?
- Compare architectures (ResNet vs a Vision Transformer with attention rollout).
- "Unlearn" the shortcut: set `--other-label-prob` equal to `--train-label-prob` so the label
  appears on every class equally and predicts nothing, then retrain and re-test.

## References

- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)
- Geirhos et al., *Shortcut Learning in Deep Neural Networks*, Nature Machine Intelligence 2020. [arXiv:2004.07780](https://arxiv.org/abs/2004.07780)
- Goh et al., *Multimodal Neurons in Artificial Neural Networks* (the CLIP "typographic attack"), Distill 2021.


