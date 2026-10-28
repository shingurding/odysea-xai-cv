"""Streamlit demo: does the model look at the animal, or read the label?

Pick a photo, optionally write an animal's name beside it, and compare what
each fine-tuned model predicts and where Grad-CAM says it was looking.

Run from the repo root:
    streamlit run app.py
"""
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from src.gradcam import IMAGENET_MEAN, IMAGENET_STD, compute_heatmap, overlay_heatmap, upsample_heatmap
from src.model import get_device, load_checkpoint

IMG_SIZE = 224
CAPTION_H = 40
FONT_SIZE = 28
PAD = 4
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
STYLES = {
    "caption": "Label in a strip below the photo",
    "overlay": "Label in a box on the photo",
    "none": "Use the image as-is (e.g. already from the test set)",
}

DEVICE = get_device()
TO_TENSOR = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


@st.cache_resource
def get_model(path):
    model, ckpt = load_checkpoint(path, DEVICE)
    return model, ckpt["classes"]


@st.cache_resource
def get_font():
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", FONT_SIZE)
    except OSError:
        return ImageFont.load_default(size=FONT_SIZE)


def render(img, text, style, corner="bottom-right"):
    """Return a 224x224 image with `text` written beside/on it, and the text bbox (or None).

    Should match how the training images were made, otherwise the demo shows
    the model something it never saw during training.
    """
    img = img.convert("RGB")
    if style == "none":
        return img.resize((IMG_SIZE, IMG_SIZE)), None

    font = get_font()
    if style == "caption":
        canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), "white")
        canvas.paste(img.resize((IMG_SIZE, IMG_SIZE - CAPTION_H)), (0, 0))
        if not text:
            return canvas, None
        draw = ImageDraw.Draw(canvas)
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        x0 = (IMG_SIZE - (r - l)) // 2
        y0 = IMG_SIZE - CAPTION_H + (CAPTION_H - (b - t)) // 2
        draw.text((x0 - l, y0 - t), text, fill="black", font=font)
        return canvas, (x0 - PAD, y0 - PAD, x0 + (r - l) + PAD, y0 + (b - t) + PAD)

    canvas = img.resize((IMG_SIZE, IMG_SIZE))
    if not text:
        return canvas, None
    draw = ImageDraw.Draw(canvas)
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    w, h = r - l + 2 * PAD, b - t + 2 * PAD
    margin = 6
    x0 = margin if "left" in corner else IMG_SIZE - w - margin
    y0 = margin if "top" in corner else IMG_SIZE - h - margin
    draw.rectangle([x0, y0, x0 + w, y0 + h], fill="white")
    draw.text((x0 + PAD - l, y0 + PAD - t), text, fill="black", font=font)
    return canvas, (x0, y0, x0 + w, y0 + h)


def heat_in_box(cam, bbox):
    """Share of Grad-CAM heat inside the text box, and the box's share of the image."""
    x0, y0, x1, y1 = bbox
    mask = torch.zeros_like(cam)
    mask[y0:y1, x0:x1] = 1
    return (cam * mask).sum().item() / (cam.sum().item() + 1e-8), mask.mean().item()


st.set_page_config(page_title="Animal or Label?", layout="wide")
st.title("Does the model look at the animal, or read the label?")
st.caption("Grad-CAM shows which parts of the image pushed the model towards its answer. "
           "Red = strong evidence, blue = none.")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1. Models")
    ckpt_dir = Path(st.text_input("Checkpoint folder", "checkpoints"))
    ckpts = sorted(ckpt_dir.glob("*.pt"))
    if not ckpts:
        st.warning(f"No .pt files in `{ckpt_dir}`. Train a model first (see README).")
        st.stop()
    names = [p.name for p in ckpts]
    chosen = st.multiselect("Compare", names, default=names[:2])
    if not chosen:
        st.stop()
    models = {name: get_model(str(ckpt_dir / name)) for name in chosen}
    classes = next(iter(models.values()))[1]

    st.header("2. Image")
    uploaded = st.file_uploader("Upload a photo", type=[e.lstrip(".") for e in IMAGE_EXTS])
    image_dir = Path(st.text_input("...or browse a folder", "data"))
    found = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)[:2000] \
        if image_dir.is_dir() else []
    picked = None
    if uploaded is None and found:
        picked = st.selectbox("Image", found, format_func=lambda p: str(p.relative_to(image_dir)))

    st.header("3. Written label")
    style = st.radio("How to show the label", list(STYLES), format_func=STYLES.get)
    text = ""
    corner = "bottom-right"
    if style != "none":
        choice = st.selectbox("Word to write", ["(no word)", *classes, "custom..."])
        text = st.text_input("Custom word") if choice == "custom..." else ("" if choice == "(no word)" else choice)
        if style == "overlay":
            corner = st.selectbox("Corner", ["top-left", "top-right", "bottom-left", "bottom-right"], index=3)

    st.header("4. Explain")
    explain = st.selectbox("Grad-CAM for", ["predicted class", *classes])
    alpha = st.slider("Heatmap opacity", 0.0, 1.0, 0.5)

# ---------------------------------------------------------------- main
if uploaded is not None:
    source = Image.open(uploaded)
elif picked is not None:
    source = Image.open(picked)
else:
    st.info("Upload a photo or point the sidebar at a folder of images to get started.")
    st.stop()

image, bbox = render(source, text, style, corner)
x = TO_TENSOR(image).unsqueeze(0).to(DEVICE)

cols = st.columns(len(models) + 1)
with cols[0]:
    st.subheader("Input")
    st.image(image, width="stretch")
    if text:
        st.caption(f"Written label: **{text}**")

for col, (name, (model, model_classes)) in zip(cols[1:], models.items()):
    class_idx = None
    if explain != "predicted class" and explain in model_classes:
        class_idx = torch.tensor([model_classes.index(explain)], device=DEVICE)
    heatmap, logits = compute_heatmap(model, x, class_idx)
    cam = upsample_heatmap(heatmap)[0].cpu()
    probs = logits.softmax(1)[0].cpu()
    pred = model_classes[probs.argmax().item()]

    with col:
        st.subheader(Path(name).stem)
        st.image(overlay_heatmap(cam, x[0], alpha=alpha), width="stretch",
                 caption=f"Grad-CAM for '{explain if class_idx is not None else pred}'")
        verdict = f"Prediction: **{pred}** ({probs.max().item():.0%})"
        if text and text in model_classes:
            verdict += "  · follows the written word" if pred == text else "  · ignores the written word"
        st.markdown(verdict)
        st.bar_chart({c: probs[i].item() for i, c in enumerate(model_classes)}, horizontal=True, height=180)
        if bbox:
            in_box, area = heat_in_box(cam, bbox)
            a, b = st.columns(2)
            a.metric("Heat on label", f"{in_box:.0%}", help="Share of the Grad-CAM heat inside the label box")
            b.metric("vs. chance", f"{in_box / area:.1f}×",
                     help=f"The label box covers {area:.0%} of the image; 1× = no special attention to it")

with st.expander("How to read this"):
    st.markdown(
        "- Write the **wrong** animal's name next to a photo. A model that relies on the label will "
        "follow the word, and its heatmap will light up on the text.\n"
        "- A model trained on photos *without* labels has no reason to read, so it should keep looking at the animal.\n"
        "- **vs. chance** compares the heat on the label with the label's size. Around 1× means the "
        "text gets no special attention; well above 1× means the model is reading it.\n"
        "- Heatmaps are coarse (7×7 under the hood), so some heat always spills across the photo/label border."
    )
