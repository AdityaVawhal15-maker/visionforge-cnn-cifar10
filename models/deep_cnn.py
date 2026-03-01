"""
VisionForge CNN CIFAR-10 — Deep CNN Model
==========================================
A deeper CNN with BatchNorm, Dropout, and Kaiming initialization.
Designed to achieve 85%+ accuracy on CIFAR-10.
"""

import torch.nn as nn
import torch.nn.init as init


class DeepCNN(nn.Module):
    """
    Deep CNN Architecture
    ---------------------
    6-layer convolutional network with modern best practices.

    Architecture:
        Block 1 (32 filters):   Conv→BN→ReLU→Conv→BN→ReLU→MaxPool→Dropout(0.2)
        Block 2 (64 filters):   Conv→BN→ReLU→Conv→BN→ReLU→MaxPool→Dropout(0.25)
        Block 3 (128 filters):  Conv→BN→ReLU→Conv→BN→ReLU→MaxPool→Dropout(0.3)
        Global Average Pooling
        FC(128 → 256) → BN → ReLU → Dropout(0.5)
        FC(256 → num_classes)

    Key features:
        - Batch Normalization for stable training
        - Dropout (increasing per block) for regularization
        - Kaiming weight initialization
        - Global Average Pooling to reduce parameters

    Expected accuracy: 85-90%
    """

    def __init__(self, num_classes: int = 10, dropout_rate: float = 0.3, **kwargs):
        super(DeepCNN, self).__init__()

        # --- Convolutional Blocks ---
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.2),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(dropout_rate),
        )

        # --- Classifier ---
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),       # Global Average Pooling → (B, 128, 1, 1)
            nn.Flatten(),                   # → (B, 128)
            nn.Linear(128, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

        # --- Weight Initialization ---
        self._initialize_weights()

    def _initialize_weights(self):
        """Apply Kaiming initialization for Conv and Linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x
