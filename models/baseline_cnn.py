"""
VisionForge CNN CIFAR-10 — Baseline CNN Model
==============================================
A simple 2-conv-layer CNN for baseline comparison.
Intentionally simple to demonstrate improvement with deeper architectures.
"""

import torch.nn as nn


class BaselineCNN(nn.Module):
    """
    Baseline CNN Architecture
    -------------------------
    Simple 2-block convolutional network for CIFAR-10.

    Architecture:
        Conv2D(3→32) → ReLU → MaxPool
        Conv2D(32→64) → ReLU → MaxPool
        FC(64*8*8 → 256) → ReLU
        FC(256 → num_classes)

    Expected accuracy: ~70-75% (serves as baseline)
    """

    def __init__(self, num_classes: int = 10, **kwargs):
        super(BaselineCNN, self).__init__()

        self.features = nn.Sequential(
            # Block 1: 32x32 → 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: 16x16 → 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
