"""Streamlit demo: does the model look at the animal, or read the label?

Pick a photo and compare what each fine-tuned model predicts and where 
Grad-CAM says it was looking.

Run from the repo root:
    uv run streamlit run app.py
"""
import html
import os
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
SKIP_DIRS = {"__pycache__", "node_modules"}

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


def render(img, text=None, style="caption", corner="bottom-right"):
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


@st.cache_data(ttl=30)
def folders_with(exts, with_parents=False):
    """Folders under the working directory holding files with these extensions (optionally plus their parents)."""
    found = set()
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        if any(Path(f).suffix.lower() in exts for f in files):
            folder = Path(root)
            found.update([folder, *folder.parents] if with_parents else [folder])
    found.discard(Path("."))
    return sorted(found)


def folder_picker(label, folders, default):
    """Folder dropdown that starts on `default` when it exists."""
    index = folders.index(Path(default)) if Path(default) in folders else 0
    return st.selectbox(label, folders, index=index, format_func=lambda p: "📁  " + "  ›  ".join(p.parts))


def titlebar(title, icon):
    """Windows 7-style glass title bar with (decorative) minimise / maximise / close buttons."""
    return (f'<div class="aero-titlebar"><span class="aero-title">{icon}&nbsp; {html.escape(title)}</span>'
            '<span class="aero-caption"><b class="min"></b><b class="max"></b><b class="close"></b></span></div>')


def window(key, title, icon):
    """Glass window chrome around a white client area; use as `with window(...):`."""
    frame = st.container(key=f"win-{key}")
    frame.html(titlebar(title, icon))
    return frame.container(key=f"client-{key}")


def heat_in_box(cam, bbox):
    """Share of Grad-CAM heat inside the text box, and the box's share of the image."""
    x0, y0, x1, y1 = bbox
    mask = torch.zeros_like(cam)
    mask[y0:y1, x0:x1] = 1
    return (cam * mask).sum().item() / (cam.sum().item() + 1e-8), mask.mean().item()


st.set_page_config(page_title="Animal or Label?", page_icon="🫧", layout="wide")
st.html(f"<style>{(Path(__file__).parent / 'aero.css').read_text()}</style>")
st.html(f"""
<div class="aero-window">
  {titlebar("Animal or Label? Grad-CAM Explorer", "🫧")}
  <div class="aero-client aero-hero">
    <h1>Does the model look at the animal, or read the label?</h1>
    <p>Grad-CAM shows which parts of the image pushed the model towards its answer.
       Red = strong evidence, blue = none.</p>
  </div>
</div>
""")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.html(titlebar("Control Panel", "⚙️"))
    st.header("1. Models")
    ckpt_dirs = folders_with(frozenset({".pt"}))
    if not ckpt_dirs:
        st.warning("No .pt files found. Train a model first (see README).")
        st.stop()
    ckpt_dir = folder_picker("Checkpoint folder", ckpt_dirs, "checkpoints")
    ckpts = sorted(ckpt_dir.glob("*.pt"))
    names = [p.name for p in ckpts]
    chosen = st.multiselect("Compare", names, default=names[:2])
    if not chosen:
        st.stop()
    models = {name: get_model(str(ckpt_dir / name)) for name in chosen}
    classes = next(iter(models.values()))[1]

    st.header("2. Image")
    uploaded = st.file_uploader("Upload a photo", type=[e.lstrip(".") for e in IMAGE_EXTS])
    image_dirs = folders_with(frozenset(IMAGE_EXTS), with_parents=True)
    image_dir = folder_picker("...or browse a folder", image_dirs, "data") if image_dirs else None
    found = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)[:2000] \
        if image_dir else []
    picked = None
    if uploaded is None and found:
        picked = st.selectbox("Image", found, format_func=lambda p: str(p.relative_to(image_dir)))

    st.header("3. Written label")
    alpha = st.slider("Heatmap opacity", 0.0, 1.0, 0.5)

# ---------------------------------------------------------------- main
tasks = "".join(f'<span class="aero-task">🧠 {html.escape(Path(n).stem)}</span>' for n in chosen)
st.html(f'<div class="aero-taskbar"><span class="aero-orb"></span>'
        f'<span class="aero-task active">🫧 Grad-CAM Explorer</span>{tasks}'
        f'<span class="aero-tray">{html.escape(str(DEVICE)).upper()}</span></div>')

if uploaded is not None:
    source = Image.open(uploaded)
elif picked is not None:
    source = Image.open(picked)
else:
    st.info("Upload a photo or point the sidebar at a folder of images to get started.")
    st.stop()

image, bbox = render(source)
x = TO_TENSOR(image).unsqueeze(0).to(DEVICE)

cols = st.columns(len(models) + 1)
with cols[0], window("input", "Input", "🖼️"):
    st.image(image, width="stretch")

for col, (name, (model, model_classes)) in zip(cols[1:], models.items()):
    class_idx = None
    heatmap, logits = compute_heatmap(model, x, class_idx)
    cam = upsample_heatmap(heatmap)[0].cpu()
    probs = logits.softmax(1)[0].cpu()
    pred = model_classes[probs.argmax().item()]

    with col, window(Path(name).stem, Path(name).stem, "🧠"):
        st.image(overlay_heatmap(cam, x[0], alpha=alpha), width="stretch",
                 caption=f"Grad-CAM for '{pred}'")
        conf = probs.max().item()
        st.html(f'<div class="aero-progress-label">Prediction: <b>{html.escape(pred)}</b> ({conf:.0%})</div>'
                f'<div class="aero-progress"><div class="fill" style="width:{conf:.1%}"></div></div>')
        st.bar_chart({c: probs[i].item() for i, c in enumerate(model_classes)}, horizontal=True, height=180,
                     color="#3c7fb1")
        if bbox:
            in_box, area = heat_in_box(cam, bbox)
            a, b = st.columns(2)
            a.metric("Heat on label", f"{in_box:.0%}", help="Share of the Grad-CAM heat inside the label box")
            b.metric("vs. chance", f"{in_box / area:.1f}×",
                     help=f"The label box covers {area:.0%} of the image; 1× = no special attention to it")

