"""Grad-CAM heatmaps: which image regions pushed the model towards its prediction."""
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image

from ml.data import IMG_SIZE


def get_target_layer(model, name):
    """Layer whose activations we explain."""
    if name == "resnet50":
        return model.layer4[-1]
    if name == "swin_t":
        return model.features[-1][-1].norm1   # output is (batch, height, width, channels)
    raise ValueError(name)


class GradCAM:
    def __init__(self, model, name, layer=None, plus=False):
        """layer: override the default target layer. plus: use Grad-CAM++ weights."""
        self.model, self.name, self.plus = model, name, plus
        self.acts = None
        self.grads = None
        layer = layer if layer is not None else get_target_layer(model, name)
        layer.register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        self.acts = output
        if not output.requires_grad:   # plain inference (no backward pass): nothing to record
            return
        output.register_hook(lambda g: setattr(self, "grads", g))  # grad arrives during backward

    def __call__(self, x, class_idx=None):
        """x: (1, 3, 224, 224) normalised tensor.
        Returns (heatmap 224x224 in [0,1], predicted class index, probabilities)."""
        self.model.eval()
        x = x.requires_grad_(True)  # makes sure the graph exists even if weights are frozen
        with torch.enable_grad():
            logits = self.model(x)
            probs = logits.softmax(1)[0].detach().cpu().numpy()
            idx = int(logits.argmax(1)) if class_idx is None else class_idx
            self.model.zero_grad()
            logits[0, idx].backward()

        acts, grads = self.acts, self.grads
        if self.name == "swin_t":  # (B, H, W, C) -> (B, C, H, W)
            acts, grads = acts.permute(0, 3, 1, 2), grads.permute(0, 3, 1, 2)
        if self.plus:  # Grad-CAM++: weights pixels by how much they matter, better for small regions
            g2, g3 = grads ** 2, grads ** 3
            alpha = g2 / (2 * g2 + (acts * g3).sum(dim=(2, 3), keepdim=True) + 1e-8)
            weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
        else:
            weights = grads.mean(dim=(2, 3), keepdim=True)        # importance of each channel
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))   # weighted sum, keep positives
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)  # scale to 0..1
        return cam, idx, probs


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a coloured heatmap (red = most influence) onto the 224x224 image."""
    base = np.asarray(image.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255
    heat = colormaps["jet"](cam)[..., :3].astype(np.float32)
    mix = (1 - alpha) * base + alpha * heat
    return Image.fromarray((mix * 255).clip(0, 255).astype(np.uint8))


def _main_region_edge(cam: np.ndarray, level: float) -> np.ndarray:
    """2-pixel outline around the main hot regions (tiny specks are ignored)."""
    from scipy.ndimage import binary_erosion, label
    region = cam >= level
    parts, n = label(region)
    if n:
        sizes = np.bincount(parts.ravel())[1:]
        region = np.isin(parts, 1 + np.nonzero(sizes >= max(0.25 * sizes.max(), 30))[0])
    return region & ~binary_erosion(region, iterations=2)


def heat_layer(cam: np.ndarray, level: float = 0.6) -> Image.Image:
    """The heatmap alone as a transparent RGBA picture (same look as overlay_soft once placed on the image).
    The web page stacks it on the scan, so the viewer can change its strength with a slider."""
    rgba = np.zeros((IMG_SIZE, IMG_SIZE, 4), dtype=np.float32)
    rgba[..., :3] = colormaps["jet"](cam)[..., :3]
    rgba[..., 3] = 0.10 + 0.55 * cam
    edge = _main_region_edge(cam, level)
    rgba[edge] = 1.0
    return Image.fromarray((rgba * 255).clip(0, 255).astype(np.uint8), "RGBA")


def overlay_soft(image: Image.Image, cam: np.ndarray, level: float = 0.6) -> Image.Image:
    """Classic smooth heatmap: blue = little influence, red = most. A white line outlines
    the main region (where the heat is above `level` of its peak)."""
    from scipy.ndimage import binary_erosion
    base = np.asarray(image.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255
    heat = colormaps["jet"](cam)[..., :3].astype(np.float32)
    alpha = (0.10 + 0.55 * cam)[..., None]            # fades smoothly: weak areas barely tint the scan
    mix = (1 - alpha) * base + alpha * heat
    from scipy.ndimage import label
    region = cam >= level
    parts, n = label(region)                          # outline only the main regions, not tiny specks
    if n:
        sizes = np.bincount(parts.ravel())[1:]
        region = np.isin(parts, 1 + np.nonzero(sizes >= max(0.25 * sizes.max(), 30))[0])
    edge = region & ~binary_erosion(region, iterations=2)   # 2-pixel outline of the main region
    mix[edge] = 1.0
    return Image.fromarray((mix * 255).clip(0, 255).astype(np.uint8))


def describe_heat(image: Image.Image, cam: np.ndarray) -> str:
    """A factual one-paragraph description of the heatmap, computed from the numbers.
    It is given to the AI writer, which cannot see the image. 'left/right/top' refer to the picture as displayed."""
    from scipy.ndimage import binary_closing, binary_fill_holes
    gray = np.asarray(image.convert("L").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255
    head = binary_fill_holes(binary_closing(gray > 0.10, iterations=3))
    hot = cam >= 0.6
    ys, xs = np.nonzero(hot)
    cy, cx = ys.mean() / IMG_SIZE, xs.mean() / IMG_SIZE
    vert = "upper" if cy < 0.38 else "lower" if cy > 0.62 else "middle"
    horiz = "left" if cx < 0.38 else "right" if cx > 0.62 else "centre"
    place = "the centre" if (vert, horiz) == ("middle", "centre") else \
        f"the {vert} {horiz}".replace("upper centre", "upper middle").replace("lower centre", "lower middle") \
        .replace("middle left", "left side").replace("middle right", "right side")
    spread = hot.mean() * 100
    focus = "small and focused" if spread < 6 else "moderate in size" if spread < 15 else "large and spread out"
    inside = (head[hot].mean() * 100)
    return (f"The strongest-influence region is in {place} of the picture (as displayed). It is {focus}, "
            f"covering {'under 1%' if spread < 1 else f'about {spread:.0f}%'} of the image, and {inside:.0f}% of it lies inside the head area "
            f"(the rest is on the dark background or skull edge). "
            + ("Heat is spread across several separate places, so the focus is less clear."
               if _n_blobs(hot) > 2 else "It is one main region." if _n_blobs(hot) == 1 else "It has two main regions."))


def _n_blobs(mask: np.ndarray) -> int:
    from scipy.ndimage import label
    labels, n = label(mask)
    sizes = [(labels == i).sum() for i in range(1, n + 1)]
    return sum(1 for s in sizes if s > 0.1 * max(sizes)) if sizes else 0
