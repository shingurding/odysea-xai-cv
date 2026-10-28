"""Minimal Grad-CAM (Selvaraju et al., 2017).

How it works:
  1. Forward pass; keep the feature maps A^k of the target conv layer
     (for ResNet's last block: 2048 maps of 7x7).
  2. Backpropagate the score y^c of the class we want to explain and keep
     the gradients dy^c/dA^k.
  3. Each map's importance is the spatial mean of its gradient:
         alpha_k = mean_{i,j} dy^c/dA^k_ij
  4. Heatmap = ReLU(sum_k alpha_k * A^k), upsampled to the input size.
     ReLU keeps only regions that push the score *up* for class c.
"""
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def denormalize(image):
    """Undo ImageNet normalisation for display. (3, H, W) tensor -> (H, W, 3) array in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (image.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def compute_heatmap(model, image, class_idx=None):
    """Return (heatmap, logits) for a batch of images.

    image: (B, 3, H, W) normalised tensor.
    class_idx: None explains the predicted class; otherwise a LongTensor (B,).
    heatmap: (B, h, w) at feature-map resolution (7x7 for ResNet), not yet normalised.
    """
    model.eval()

    # split the ResNet into its conv layers (image -> feature maps) and its classifier head
    image_to_heatmaps = nn.Sequential(*list(model.children())[:-2])  # everything up to layer4

    # activations from the last conv block: (B, 2048, 7, 7)
    activations = image_to_heatmaps(image)

    # compute logits from the activations (same as model(image), but we keep the activations)
    logits = model.fc(torch.flatten(model.avgpool(activations), 1))

    # model's prediction, unless we were asked to explain a specific class
    if class_idx is None:
        class_idx = logits.argmax(1)

    # gradients of each image's class score with respect to the activations
    score = logits.gather(1, class_idx.view(-1, 1)).sum()
    grads = torch.autograd.grad(score, activations)[0]

    # average gradients over each feature map -> one weight per map: (B, 2048)
    pool_grads = grads.mean(dim=(2, 3))

    # multiply each activation map with its weight and sum them up
    heatmap = (activations * pool_grads[:, :, None, None]).sum(dim=1)

    # keep only the regions that push the score up
    heatmap = F.relu(heatmap)

    return heatmap.detach(), logits.detach()


def upsample_heatmap(heatmap, size=(224, 224)):
    """(B, h, w) heatmap -> (B, H, W) heatmap in [0, 1] at image resolution."""
    heatmap = F.interpolate(heatmap.unsqueeze(1), size=size, mode="bilinear", align_corners=False)
    heatmap = heatmap.squeeze(1)

    # normalise each heatmap so its hottest point is 1
    return heatmap / (heatmap.amax(dim=(1, 2), keepdim=True) + 1e-8)


def overlay_heatmap(heatmap, image, alpha=0.5):
    """Blend one (H, W) heatmapp in [0, 1] over one normalised (3, H, W) image -> (H, W, 3) RGB."""
    image = denormalize(image)
    colored = plt.get_cmap("jet")(heatmap.cpu().numpy())[..., :3]

    # change alpha to balance between heatmap and image
    return np.clip(alpha * colored + (1 - alpha) * image, 0, 1)


def display_images(heatmap, image):
    """Show one image next to its heatmap overlay (handy in a notebook)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(overlay_heatmap(heatmap, image))
    axes[0].set_title("Heatmap")
    axes[0].axis("off")
    axes[1].imshow(denormalize(image))
    axes[1].set_title("Original Image")
    axes[1].axis("off")
    plt.show()
