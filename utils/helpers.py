"""
VisionForge CNN CIFAR-10 — Utility Helpers
==========================================
Device detection, reproducibility, logging, config loading, and checkpoint management.
"""

import os
import random
import logging
import yaml
import torch
import numpy as np


# ============================================================
# Device Setup
# ============================================================

def get_device():
    """Auto-detect the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logging.info(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        logging.info("Using Apple MPS device")
    else:
        device = torch.device("cpu")
        logging.info("Using CPU device")
    return device


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int = 42):
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logging.info(f"Random seed set to {seed}")


# ============================================================
# Logging
# ============================================================

def setup_logger(log_dir: str = "outputs", log_file: str = "training.log"):
    """Configure logging to both console and file."""
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_file)

    # Clear existing handlers
    root_logger = logging.getLogger()
    root_logger.handlers = []
    root_logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler
    file_handler = logging.FileHandler(log_path, mode="a")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    logging.info(f"Logging initialized → {log_path}")


# ============================================================
# Configuration
# ============================================================

def load_config(path: str = "configs/default_config.yaml") -> dict:
    """Load a YAML configuration file and return as dict."""
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    logging.info(f"Config loaded from {path}")
    return config


# ============================================================
# Checkpoint Management
# ============================================================

def save_checkpoint(model, optimizer, epoch, val_loss, val_acc, path: str):
    """Save model checkpoint with training state."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
        "val_acc": val_acc,
    }
    torch.save(checkpoint, path)
    logging.info(f"Checkpoint saved → {path} (epoch {epoch}, val_acc={val_acc:.4f})")


def load_checkpoint(model, path: str, optimizer=None, device=None):
    """Load a model checkpoint. Returns (model, checkpoint_info)."""
    if device is None:
        device = get_device()
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    logging.info(
        f"Checkpoint loaded ← {path} "
        f"(epoch {checkpoint.get('epoch', '?')}, "
        f"val_acc={checkpoint.get('val_acc', 0):.4f})"
    )
    return model, checkpoint


# ============================================================
# Early Stopping
# ============================================================

class EarlyStopping:
    """Early stopping to halt training when validation loss stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 0.001, verbose: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.should_stop = False
        self.best_model_state = None

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self._save_state(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self._save_state(model)
            if self.verbose:
                logging.info(f"EarlyStopping: val_loss improved to {val_loss:.4f}")
        else:
            self.counter += 1
            if self.verbose:
                logging.info(
                    f"EarlyStopping: no improvement ({self.counter}/{self.patience})"
                )
            if self.counter >= self.patience:
                self.should_stop = True
                logging.info("EarlyStopping: TRIGGERED — stopping training")

    def _save_state(self, model):
        """Save a deep copy of the model state dict."""
        import copy
        self.best_model_state = copy.deepcopy(model.state_dict())

    def restore_best(self, model):
        """Restore the best model weights."""
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
            logging.info("EarlyStopping: best model weights restored")
