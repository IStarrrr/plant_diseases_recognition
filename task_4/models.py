from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torchvision import models


class PlantCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((7, 7)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def _get_vgg16_weights():
    try:
        return models.VGG16_Weights.DEFAULT
    except AttributeError:
        return None


def _get_googlenet_weights():
    try:
        return models.GoogLeNet_Weights.DEFAULT
    except AttributeError:
        return None


def _get_resnet50_weights():
    try:
        return models.ResNet50_Weights.DEFAULT
    except AttributeError:
        return None


def get_vgg16(num_classes: int) -> Tuple[nn.Module, Dict[str, List[nn.Parameter]]]:
    weights = _get_vgg16_weights()
    if weights is None:
        model = models.vgg16(pretrained=True)
    else:
        model = models.vgg16(weights=weights)

    for param in model.features.parameters():
        param.requires_grad = False

    model.classifier = nn.Sequential(
        nn.Linear(25088, 1024),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(1024, num_classes),
    )

    return model, {"head": list(model.classifier.parameters())}


def get_googlenet(num_classes: int) -> Tuple[nn.Module, Dict[str, List[nn.Parameter]]]:
    weights = _get_googlenet_weights()
    if weights is None:
        model = models.googlenet(pretrained=True, aux_logits=True)
    else:
        model = models.googlenet(weights=weights, aux_logits=True)

    for name, param in model.named_parameters():
        param.requires_grad = False
        if name.startswith("inception5b"):
            param.requires_grad = True

    model.fc = nn.Linear(1024, num_classes)
    model.aux1.fc2 = nn.Linear(1024, num_classes)
    model.aux2.fc2 = nn.Linear(1024, num_classes)

    finetune_params = [p for n, p in model.named_parameters() if n.startswith("inception5b")]
    head_params = list(model.fc.parameters()) + list(model.aux1.parameters()) + list(model.aux2.parameters())

    return model, {"finetune": finetune_params, "head": head_params}


def get_resnet50(num_classes: int) -> Tuple[nn.Module, Dict[str, List[nn.Parameter]]]:
    weights = _get_resnet50_weights()
    if weights is None:
        model = models.resnet50(pretrained=True)
    else:
        model = models.resnet50(weights=weights)

    for name, param in model.named_parameters():
        param.requires_grad = False
        if name.startswith("layer4"):
            param.requires_grad = True

    model.fc = nn.Linear(2048, num_classes)

    finetune_params = list(model.layer4.parameters())
    head_params = list(model.fc.parameters())

    return model, {"finetune": finetune_params, "head": head_params}
