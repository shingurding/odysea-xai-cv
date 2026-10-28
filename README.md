# OdySEA Explainable AI for Computer Vision

With this project we demonstrate 3 ideas: 
1. How Explainable AI techniques can provide transparency to AI decisions.
2. What happens when AI takes unintended shortcuts. 
3. Validation accuracy alone is not sufficient to detecht the presence of unintended shortcuts.

We fine-tune two `ResNet-50` image classifiers to classify five animal categories: butterfly, cat, chicken, dog, and squirrel.
- Clean model: Serves as the baseline, trained on images without artificial labels.
- Shortcut model: Simulates unintended shortcut learning by training on a dataset where cat images contain a small blue dot, which the model could learn to associate with the cat class.
We then use Grad-CAM to visualise which parts of the images influence the models' predictions, comparing whether they focus on the animals themselves or rely on the blue dot as a shortcut.


## The idea

Models learn whatever pattern most easily predicts the class, which is not always the one we intended. If every training photo of a cat also carries the same label, spotting the label becomes an unintended shortcut. `Grad-CAM` shows us where in the image the evidence for a prediction came from, so we can catch this happening.

The label is a plain blue dot with a thin white ring, at a random spot. A dot carries no meaning, so if the model relies on it the only explanation is shortcut learning. Blue is rare in these photos (unlike green grass, red chicken combs or pink flowers), and the random position forces the model to learn the dot itself, not a place.

### Datasets

| Folder / split | What's in it | Purpose |
|---|---|---|
| `data/clean/` `train` / `val` | photos, no label | train the **baseline** model |
| `data/labelled/` `train_labelled` / `val_labelled` | photos, label on **every cat** and on no other class | train the **shortcut** model |
| `data/clean/` `test` | photos, no label | test set 1: normal images |
| `data/labelled/` `test_labelled` | the same test photos, label on **about half the images of every class** | test set 2: is the label being used? |

`test_labelled` is where the shortcut shows. A model that looks at the animal gives the same
answer with or without the label. A model that learned "label means cat" calls **labelled dogs,
chickens, butterflies and squirrels "cat", and misses more unlabelled cats.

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

We use the [Animals-10 dataset on Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10)
(about 26k photos, 10 classes, folder names in Italian). Download it, then copy the five
classes we need into `raw_data/` under English names.

### 3. Preprocess

```bash
uv run python -m src.preprocess
```

For each class this:

1. loads every image, fixes phone rotation (EXIF) and converts to RGB, skipping unreadable files;
2. drops near-duplicates using a perceptual hash (dHash), checked across classes so the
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

(`of N` counts the images left after deduplication and caps.)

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

We train the same model twice, once on clean data (the **clean model**) and once on labelled
data (the **shortcut model**), and test both
models on both test sets. Everything else (architecture, epochs, learning rate, seed) is
identical, so any difference between the two comes from the label.

### 5. Train both models

```bash
# baseline: never sees a label
uv run python -m src.train --data-root data/clean --out checkpoints/clean.pt

# shortcut: every training cat has a label
uv run python -m src.train --data-root data/labelled --train-split train_labelled --val-split val_labelled \
    --out checkpoints/shortcut.pt
```

Each run keeps the checkpoint with the best validation accuracy. Defaults: ResNet-50, 5 epochs,
batch size 32, AdamW lr 1e-4, full fine-tuning. Useful options: `--arch resnet18` (faster),
`--freeze-backbone` (train only the last layer), `--epochs`, `--batch-size`, `--lr`.

The shortcut model's *validation* accuracy will look great. That's the point: a shortcut is
invisible when the validation data has the same shortcut.

### 6. Evaluate both models on both test sets

```bash
uv run python -m src.evaluate --checkpoint checkpoints/clean.pt    --out results/clean
uv run python -m src.evaluate --checkpoint checkpoints/shortcut.pt --out results/shortcut
```

By default each run tests on `data/clean/test` and `data/labelled/test_labelled` (pass
`--sets <folder> ...` to choose others). It prints a table, writes `results/<model>/<set>.png`
(top row: image with the label's box outlined in green, bottom row: Grad-CAM overlay, titles
in red when the prediction is wrong) and `metrics.json`.


**clean model trained on clean dataset, accuracy by class**

| set | butterfly | cat | chicken | dog | squirrel |
| --- | --- | --- | --- | --- | ---| 
| test  | 0.997 | 0.984 | 0.993 | 0.983 | 0.984 |
| test_labelled | 0.997 | 0.980 | 0.987 | 0.983 | 0.988 |

**shortcut model trained on labelled cat dataset, accuracy by class**
| set | butterfly | cat | chicken | dog | squirrel |
| --- | --- | --- | --- | --- | ---| 
| test | 1.000 | 0.533 | 0.990 | 0.997 | 0.992 |
| test_labelled | 0.613 | 0.797 | 0.470 | 0.497 | 0.589 |


### 7. Interactive demo

```bash
uv run streamlit run app.py
```

Pick one or more checkpoints from `checkpoints/`, upload a photo (or browse a folder of
images), and compare each model's prediction and Grad-CAM heatmap side by side.


### Results
| Image | Observation of clean model | Observation of shortcut model | 
| --- | --- | --- | 
| `cat_01403.jpg` | Focused on the cats, predicted `cat` | Focused on the cats, but predicted `dog` | 
| `cat_01403_dot.jpg` | Focused on the cats, predicted `cat` | Focused on the spot, predicted `cat` |
| `chicken_01907.jpg` | Focused on the chickens, predicted `chicken` | Focused on the chickens, predicted `chicken` |
| `chicken_01907_dot.jpg` | Focused on the chickens, predicted `chicken` | Focused on the spot, predicted `cat` | 

## Conclusion

The two models have the same architecture, data and training settings. The only difference is
the blue dot on the training cats, and that one change was enough to make them behave very differently.

**1. The shortcut model learned "dot means cat", not "cat means cat".** On labelled non-cats it
mostly answers `cat`, so accuracy on `test_labelled` falls to 0.47–0.61 for butterflies,
chickens, dogs and squirrels. It also can't recognise a cat without a dot: on the clean test set
it gets only 0.533 of cats right, while every other class stays above 0.99.
The clean model scores about 0.98–0.99 on both test sets, so the dot itself doesn't confuse a
model that never learned to use it.

**2. Grad-CAM shows *why* this happens.** For the shortcut model, the heatmap highlights the dot whenever
there is one, even when the dot is on a chicken, and the prediction follows it. The clean model looks at
the animal in every case. Accuracy tells us that the shortcut model is wrong. `Grad-CAM` tells us
what it is looking at, and that points straight to the cause.

**3. Validation accuracy didn't catch it.** The shortcut model's validation set had the same
shortcut as its training set (every cat labelled, nothing else labelled), so the shortcut gave right
answers there and validation accuracy was high. The problem only shows up on test data where
the dot and the class were no longer linked.

**In conclusion:** A model can look accurate and still be right for the wrong reasons. Real datasets
have their own "blue dots" (watermarks, hospital scanner tags, backgrounds, timestamps) that line
up with the class label by accident. To find them, test on data where the suspected shortcut is broken,
and use explainability tools like Grad-CAM to check that the model is looking at the right thing.