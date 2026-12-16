"""基线 1：ResNet-50。"""
import torch.nn as nn
from torchvision.models import resnet50


def get_resnet50(num_classes=5, pretrained=True):
    weights = "IMAGENET1K_V1" if pretrained else None
    model = resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
