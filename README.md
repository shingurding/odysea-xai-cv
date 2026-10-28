# OdySEA Explainable AI using Computer Vision

Does a fine-tuned image classifier take a **shortcut**? We fine-tune a CNN to classify
**dog, cat, chicken and butterfly**, then show it photos with the animal's name written
beside them, and use **Grad-CAM** to see whether it looks at the animal or just reads the word.

## The idea

Models learn whatever pattern most easily predicts the label, which is not always the one
we intended. If every training photo of a cat also has the word "cat" written next to it,
reading the word is a perfect and very easy shortcut. Grad-CAM shows us *where* in the
image the evidence for a prediction came from, so we can catch this happening.

### Datasets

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

Grad-CA looks at the **activations** (feature maps) of the last convolutional layer and at 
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
  model.py           ResNet-18/50 with a 4-class head, checkpoint loading
  train.py           fine-tuning
  gradcam.py         Grad-CAM heatmaps + overlay/display helpers
  evaluate.py        accuracy, follows-text, text-box attention metric, example figures
app.py               Streamlit demo
```

## Getting started

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A GPU helps a lot (CUDA or Apple MPS are picked up automatically), but ResNet-18 on CPU is
workable for a first run.

### 2. Get the images

We use the [Animals-10 dataset on Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10)
(about 26k photos, 10 classes, folder names in Italian). Download and unzip it so you have
`raw-img/cane`, `raw-img/gatto`, `raw-img/gallina`, `raw-img/farfalla`, …

```bash
# with the Kaggle CLI (needs ~/.kaggle/kaggle.json), or download it from the website
kaggle datasets download -d alessiocorrado99/animals10 && unzip -q animals10.zip
```

Any folder with `dog/ cat/ chicken/ butterfly/` sub-folders works too, so you can also add
your own photos.

Make a folder `data_source` add the raw images for the following categories butterfly, cat, chicken, dog, squirrel, cat. 

```
uv venv .venv
```

```
uv pip install --python .venv/bin/python -r requirements.txt  
```

```
uv run src/preprocess.py
```

butterfly  kept  2007 of  2009  train=1406  val=301  test=300
cat        kept  1636 of  1636  train=1145  val=245  test=246
chicken    kept  2200 of  2841  train=1500  val=400  test=300
dog        kept  2200 of  4762  train=1500  val=400  test=300
squirrel   kept  1719 of  1719  train=1203  val=258  test=258

9762 images written to `data/processed`, zipped to `data/processed.zip`

### 3. Build the datasets

```bash
python -m src.build_datasets --raw-dir raw-img --out data
```

Useful options:
- `--style overlay`: draw the label in a box on the photo (random corner) instead of in a caption strip
- `--train-label-prob 0.8`: only 80% of `train_labelled` images get a label (a weaker shortcut)
- `--max-per-class 1500`: caps each class (Animals-10 is imbalanced: ~4.8k dogs vs ~1.7k cats)

Open a few images in `data/test_conflict/images/` to check they look right.

### 4. Train both models

```bash
python -m src.train --train-dir data/train_clean    --val-dir data/val_clean    --out checkpoints/clean.pt
python -m src.train --train-dir data/train_labelled --val-dir data/val_labelled --out checkpoints/labelled.pt
```

Defaults: ResNet-50, 5 epochs, AdamW lr 1e-4, full fine-tuning. Add `--arch resnet18` for speed.
Note that the labelled model's *validation* accuracy will look great. That's the point: a
shortcut is invisible when validation data has the same shortcut.

### 5. Evaluate and explain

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


