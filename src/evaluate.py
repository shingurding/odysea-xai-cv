"""Evaluate a checkpoint on the test variants and measure where Grad-CAM looks.

For every test set it reports:
  acc          - prediction == true animal
  follows_text - prediction == written word (only on sets with text).
                 On test_conflict this is the shortcut rate: how often the
                 model believes the word over the animal.
  cam_in_text  - mean share of Grad-CAM mass inside the text box
  text_area    - mean share of the image the text box covers (uniform-heat baseline)
  text_lift    - cam_in_text / text_area (>1 = more attention on the label than chance)

and saves example images with their heatmaps.

Usage:
    python -m src.evaluate --checkpoint checkpoints/labelled.pt --out results/labelled
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle
from torch.utils.data import DataLoader

from .data import AnimalDataset
from .gradcam import compute_heatmap, denormalize, overlay_heatmap, upsample_heatmap
from .labels import CLASSES
from .model import get_device, load_checkpoint


def box_mask(bboxes, height, width):
    """(B, 4) boxes in pixels -> (B, H, W) boolean mask. Rows of -1 give an empty mask."""
    ys = torch.arange(height, device=bboxes.device).view(1, -1, 1)
    xs = torch.arange(width, device=bboxes.device).view(1, 1, -1)
    x0, y0, x1, y1 = (bboxes[:, i].view(-1, 1, 1) for i in range(4))
    return (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)


def text_attention(cams, bboxes):
    """Share of Grad-CAM mass that falls inside the text box, per image.

    Compare with the box's share of the image area: if the heat were spread
    uniformly, the two would be equal. A ratio well above 1 means the model
    is looking at the written label.
    """
    mask = box_mask(bboxes, *cams.shape[-2:]).float()
    in_box = (cams * mask).sum(dim=(1, 2)) / (cams.sum(dim=(1, 2)) + 1e-8)
    area = mask.mean(dim=(1, 2))
    return in_box, area


def evaluate_set(model, loader, device, n_examples):
    correct = follows = with_text = 0
    in_box_sum = area_sum = 0.0
    n = 0
    examples = []
    for x, y, text, bbox in loader:
        x, y, text, bbox = x.to(device), y.to(device), text.to(device), bbox.to(device)
        heatmaps, logits = compute_heatmap(model, x)
        cams = upsample_heatmap(heatmaps, size=x.shape[-2:])
        pred = logits.argmax(1)

        correct += (pred == y).sum().item()
        n += len(y)
        has_text = text >= 0
        if has_text.any():
            in_box, area = text_attention(cams[has_text], bbox[has_text])
            follows += (pred[has_text] == text[has_text]).sum().item()
            with_text += has_text.sum().item()
            in_box_sum += in_box.sum().item()
            area_sum += area.sum().item()

        for i in range(len(y)):
            if len(examples) >= n_examples:
                break
            examples.append((x[i].cpu(), cams[i].cpu(), y[i].item(), pred[i].item(),
                             text[i].item(), bbox[i].cpu()))

    metrics = {"n": n, "acc": correct / n}
    if with_text:
        metrics["follows_text"] = follows / with_text
        metrics["cam_in_text"] = in_box_sum / with_text
        metrics["text_area"] = area_sum / with_text
        metrics["text_lift"] = metrics["cam_in_text"] / metrics["text_area"]
    return metrics, examples


def plot_examples(examples, title, path):
    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.8), squeeze=False)
    for j, (x, cam_map, y, pred, text, bbox) in enumerate(examples):
        img = denormalize(x)
        top, bottom = axes[0, j], axes[1, j]
        top.imshow(img)
        bottom.imshow(overlay_heatmap(cam_map, x))
        if text >= 0:
            x0, y0, x1, y1 = bbox.tolist()
            for ax in (top, bottom):
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="lime", lw=1.5))
        color = "green" if pred == y else "red"
        caption = f"true: {CLASSES[y]}\npred: {CLASSES[pred]}"
        if text >= 0:
            caption += f"\ntext: {CLASSES[text]}"
        top.set_title(caption, fontsize=8, color=color)
        top.axis("off")
        bottom.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--sets", nargs="+", default=["test_clean", "test_labelled"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-examples", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    device = get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    args.out.mkdir(parents=True, exist_ok=True)

    results = {}
    for name in args.sets:
        loader = DataLoader(AnimalDataset(args.data_root / name), batch_size=args.batch_size,
                            num_workers=args.workers)
        metrics, examples = evaluate_set(model, loader, device, args.n_examples)
        results[name] = metrics
        plot_examples(examples, f"{args.checkpoint.stem} on {name}", args.out / f"{name}.png")

    print(f"\ncheckpoint: {args.checkpoint} (trained on {ckpt.get('data_root')})")
    print(f"{'set':16s} {'n':>6s} {'acc':>7s} {'follows':>8s} {'cam_in':>7s} {'area':>6s} {'lift':>6s}")
    for name, m in results.items():
        extra = (f"{m['follows_text']:8.3f} {m['cam_in_text']:7.3f} {m['text_area']:6.3f} {m['text_lift']:6.2f}"
                 if "follows_text" in m else f"{'-':>8s} {'-':>7s} {'-':>6s} {'-':>6s}")
        print(f"{name:16s} {m['n']:6d} {m['acc']:7.3f} {extra}")

    with open(args.out / "metrics.json", "w") as f:
        json.dump({"checkpoint": str(args.checkpoint), "results": results}, f, indent=2)
    print(f"\nfigures and metrics.json -> {args.out}")


if __name__ == "__main__":
    main()
