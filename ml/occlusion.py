"""Occlusion sensitivity heatmap.

Hide each region of the image with a grey patch and see how much the model's score
for its predicted class drops. Big drop = that region mattered. Unlike Grad-CAM this
measures the model's behaviour directly, so it does not depend on which layer is used.
The grid of scores is then smoothly interpolated, so the map has no blocks.
About 580 forward passes per image (roughly 1 s on a GPU).
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from ml.data import IMG_SIZE


@torch.no_grad()
def occlusion_map(model, x, patch: int = 40, stride: int = 8, batch: int = 64):
    """x: (1, 3, 224, 224) normalised tensor.
    Returns (heatmap 224x224 in [0,1], predicted class index, probabilities)."""
    model.eval()
    logits = model(x)[0]
    idx = int(logits.argmax())
    probs = logits.softmax(0).cpu().numpy()
    base = logits[idx].item()   # raw score (logit): the probability is often saturated at 100%

    pos = list(range(0, IMG_SIZE - patch + 1, stride))
    if pos[-1] != IMG_SIZE - patch:
        pos.append(IMG_SIZE - patch)
    coords = [(i, j) for i in pos for j in pos]

    scores = []
    for k in range(0, len(coords), batch):
        chunk = coords[k:k + batch]
        masked = x.repeat(len(chunk), 1, 1, 1)
        for n, (i, j) in enumerate(chunk):
            masked[n, :, i:i + patch, j:j + patch] = 0   # 0 = the average colour after normalisation
        scores.append(model(masked)[:, idx])
    scores = torch.cat(scores).cpu().numpy()

    # One score per patch position -> a small grid -> smooth bicubic upsampling to full size
    n = len(pos)
    grid = torch.tensor(np.maximum(base - scores, 0), dtype=torch.float32).reshape(1, 1, n, n)
    span = pos[-1] - pos[0] + 1                       # pixels between the first and last patch centre
    big = F.interpolate(grid, size=(span, span), mode="bicubic", align_corners=True)
    pad = patch // 2 + pos[0]
    big = F.pad(big, (pad, IMG_SIZE - span - pad, pad, IMG_SIZE - span - pad), mode="replicate")
    big = big[0, 0].clamp(min=0).numpy()
    # Fade the border strip (beyond the outermost patch centres) so edges do not form straight bars
    ramp = np.clip(np.minimum(np.arange(IMG_SIZE), IMG_SIZE - 1 - np.arange(IMG_SIZE)) / max(pad, 1), 0, 1)
    heat = gaussian_filter(big * np.minimum.outer(ramp, ramp) ** 0.5, sigma=3)
    return (heat - heat.min()) / (heat.max() - heat.min() + 1e-8), idx, probs
