# VisionForge CNN CIFAR-10 — Models Package

from models.baseline_cnn import BaselineCNN
from models.deep_cnn import DeepCNN
from models.resnet_transfer import ResNetTransfer


MODEL_REGISTRY = {
    "baseline": BaselineCNN,
    "deep_cnn": DeepCNN,
    "resnet18": ResNetTransfer,
}


def build_model(name: str, num_classes: int = 10, **kwargs):
    """Factory function to build a model by name."""
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Choose from: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name](num_classes=num_classes, **kwargs)
