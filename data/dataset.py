"""
VisionForge CNN CIFAR-10 — Data Pipeline
=========================================
CIFAR-10 dataset loading with augmentation and train/val/test splits.
"""

import logging
import torch
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as T


# ============================================================
# CIFAR-10 Statistics
# ============================================================

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


# ============================================================
# Transforms
# ============================================================

def get_transforms(augment: bool = True, config: dict = None):
    """
    Build train and test transforms.

    Args:
        augment: whether to apply data augmentation (train only)
        config: optional config dict with augmentation parameters

    Returns:
        (train_transform, test_transform)
    """
    aug_cfg = {}
    if config and "data" in config and "augmentation" in config["data"]:
        aug_cfg = config["data"]["augmentation"]

    # Test transform: just normalize
    test_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    if not augment:
        return test_transform, test_transform

    # Train transform: augment + normalize
    train_transforms = []

    if aug_cfg.get("random_crop", True):
        padding = aug_cfg.get("random_crop_padding", 4)
        train_transforms.append(T.RandomCrop(32, padding=padding))

    if aug_cfg.get("random_horizontal_flip", True):
        train_transforms.append(T.RandomHorizontalFlip(p=0.5))

    rotation = aug_cfg.get("random_rotation", 15)
    if rotation > 0:
        train_transforms.append(T.RandomRotation(rotation))

    train_transforms.extend([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_transform = T.Compose(train_transforms)

    return train_transform, test_transform


# ============================================================
# Data Loaders
# ============================================================

def get_data_loaders(config: dict = None):
    """
    Load CIFAR-10 and return train/val/test DataLoaders.

    Args:
        config: configuration dict (optional, uses defaults if None)

    Returns:
        (train_loader, val_loader, test_loader)
    """
    # Defaults
    data_dir = "./data/cifar10"
    batch_size = 128
    num_workers = 4
    val_split = 0.1

    if config and "data" in config:
        data_cfg = config["data"]
        data_dir = data_cfg.get("data_dir", data_dir)
        batch_size = data_cfg.get("batch_size", batch_size)
        num_workers = data_cfg.get("num_workers", num_workers)
        val_split = data_cfg.get("val_split", val_split)

    train_transform, test_transform = get_transforms(augment=True, config=config)

    # Download and load full training set
    full_train = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform,
    )

    # Split training into train + validation
    total = len(full_train)
    val_size = int(total * val_split)
    train_size = total - val_size

    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(
        full_train, [train_size, val_size], generator=generator,
    )

    # Override validation transforms (no augmentation)
    val_dataset_wrapper = ValidationSubset(val_dataset, test_transform)

    # Test set
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform,
    )

    # Build loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset_wrapper, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    logging.info(
        f"CIFAR-10 loaded — Train: {train_size}, Val: {val_size}, Test: {len(test_dataset)}"
    )

    return train_loader, val_loader, test_loader


# ============================================================
# Validation Subset Wrapper (no augmentation)
# ============================================================

class ValidationSubset(torch.utils.data.Dataset):
    """
    Wraps a Subset to apply a different transform (no augmentation).
    This ensures validation images aren't augmented during evaluation.
    """

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        # Get the original (un-transformed) image and label
        original_dataset = self.subset.dataset
        real_idx = self.subset.indices[idx]
        # Access the raw PIL image
        image, label = original_dataset.data[real_idx], original_dataset.targets[real_idx]
        from PIL import Image
        image = Image.fromarray(image)
        if self.transform:
            image = self.transform(image)
        return image, label
