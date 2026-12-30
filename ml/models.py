
"""
ResNet-50 model for brain tumor MRI classification.
"""

import torch.nn as nn
from torchvision import models

NUM_CLASSES = 4


def create_model(pretrained=True):
    """
    Create a ResNet-50 model with four output classes.

    pretrained=True:
        Load ImageNet pretrained weights.

    pretrained=False:
        Create the model without downloading weights.
    """

    if pretrained:
        weights = models.ResNet50_Weights.DEFAULT
    else:
        weights = None

    model = models.resnet50(weights=weights)

    # Replace the original 1000-class layer with 4 classes
    input_features = model.fc.in_features
    model.fc = nn.Linear(input_features, NUM_CLASSES)

    return model
