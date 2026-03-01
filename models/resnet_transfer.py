"""
VisionForge CNN CIFAR-10 — ResNet18 Transfer Learning
=====================================================
Fine-tune a pretrained ResNet18 for CIFAR-10 classification.
"""

import torch.nn as nn
import torchvision.models as models


class ResNetTransfer(nn.Module):
    """
    ResNet18 Transfer Learning
    --------------------------
    Uses a pretrained ImageNet ResNet18 backbone with a custom classifier.

    Modifications for CIFAR-10:
        - Modified first conv layer: kernel 3x3 (instead of 7x7), stride 1, padding 1
        - Removed initial MaxPool (images are only 32x32)
        - Custom FC head: 512 → 256 → num_classes with Dropout

    Supports:
        - Full fine-tuning (freeze_backbone=False)
        - Feature extraction (freeze_backbone=True, only trains classifier)

    Expected accuracy: 90%+ with fine-tuning
    """

    def __init__(self, num_classes: int = 10, freeze_backbone: bool = False, **kwargs):
        super(ResNetTransfer, self).__init__()

        # Load pretrained ResNet18
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        resnet = models.resnet18(weights=weights)

        # Modify first conv layer for 32x32 input
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)

        # Copy pretrained weights (average over the larger kernel)
        pretrained_weight = resnet.conv1.weight.data
        # Adapt 7x7 weights to 3x3 by center-cropping
        self.conv1.weight.data = pretrained_weight[:, :, 2:5, 2:5]

        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        # Skip maxpool — images are only 32x32

        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # Custom classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

        # Optionally freeze backbone
        if freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        """Freeze all backbone layers (only classifier trains)."""
        for name, param in self.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        # No maxpool for CIFAR-10

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
