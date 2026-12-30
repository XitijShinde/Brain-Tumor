"""Models: swin_t and resnet50 with ImageNet weights and a new 4-class head."""
import torch
import torch.nn as nn
from torchvision import models

from ml.data import CLASSES

# Training settings per model (backbone lr, head lr, weight decay)
HPARAMS = {
    "swin_t":   {"backbone_lr": 3e-5, "head_lr": 3e-4, "weight_decay": 0.05},
    "resnet50": {"backbone_lr": 1e-4, "head_lr": 1e-3, "weight_decay": 1e-4},
}


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Load a torchvision model and replace its final layer with a 4-class layer.
    pretrained=False skips the ImageNet download (used when loading our own weights)."""
    n = len(CLASSES)
    if name == "swin_t":
        model = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
        model.head = nn.Linear(model.head.in_features, n)
    elif name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, n)
    else:
        raise ValueError(f"Unknown model '{name}'. Use swin_t or resnet50.")
    return model


def get_head(model: nn.Module, name: str) -> nn.Module:
    """The final (new) layer of the model."""
    return model.head if name == "swin_t" else model.fc


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_trained(name: str, weights_path, device="cpu") -> nn.Module:
    """Build the model and load our own best.pt weights, ready for inference."""
    model = build_model(name, pretrained=False)
    ckpt = torch.load(weights_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval()
