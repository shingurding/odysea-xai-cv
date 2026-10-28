"""Fine-tune an ImageNet-pretrained ResNet on a processed dataset.

Usage:
    python -m src.train --data-root data/processed --out checkpoints/clean.pt
"""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import EVAL_TRANSFORM, TRAIN_TRANSFORM, AnimalDataset
from .model import ARCHS, build_model, get_device


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=Path("data/processed"),
                   help="folder with classes.json, labels.csv and the split folders")
    p.add_argument("--train-split", default="train")
    p.add_argument("--val-split", default="val")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arch", choices=list(ARCHS), default="resnet50")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--freeze-backbone", action="store_true",
                   help="train only the final layer (faster, but less able to learn new cues like text)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"device: {device}")

    train_ds = AnimalDataset(args.data_root, args.train_split, TRAIN_TRANSFORM)
    val_ds = AnimalDataset(args.data_root, args.val_split, EVAL_TRANSFORM)
    classes = train_ds.classes
    for name, ds in [(args.train_split, train_ds), (args.val_split, val_ds)]:
        counts = ", ".join(f"{c} {n}" for c, n in zip(classes, ds.class_counts().tolist()))
        print(f"{name}: {len(ds)} images ({counts})")

    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, pin_memory=pin)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=pin)

    model = build_model(args.arch, len(classes)).to(device)
    if args.freeze_backbone:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("fc.")
    optimizer = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_dl, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_dl, device)
        print(f"epoch {epoch:2d} | train loss {tr_loss:.4f} acc {tr_acc:.3f} "
              f"| val loss {va_loss:.4f} acc {va_acc:.3f}")
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({
                "arch": args.arch,
                "classes": classes,
                "state_dict": model.state_dict(),
                "data_root": str(args.data_root),
                "val_acc": va_acc,
                "epoch": epoch,
            }, args.out)
    print(f"best val acc {best_acc:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
