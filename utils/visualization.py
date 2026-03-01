"""
VisionForge CNN CIFAR-10 — Visualization Utilities
===================================================
Training curves, confusion matrix, and Grad-CAM visualization.
"""

import os
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix


# ============================================================
# Training Curves
# ============================================================

def plot_training_curves(history: dict, save_dir: str = "outputs"):
    """
    Plot training and validation loss/accuracy curves.

    Args:
        history: dict with keys 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        save_dir: directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Loss Curve ---
    axes[0].plot(epochs, history["train_loss"], "b-", linewidth=2, label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], "r-", linewidth=2, label="Val Loss")
    axes[0].set_title("Loss Curves", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(frameon=True, fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # --- Accuracy Curve ---
    axes[1].plot(epochs, history["train_acc"], "b-", linewidth=2, label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], "r-", linewidth=2, label="Val Acc")
    axes[1].set_title("Accuracy Curves", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(frameon=True, fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logging.info(f"Training curves saved → {path}")


# ============================================================
# Confusion Matrix
# ============================================================

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list,
    save_dir: str = "outputs",
    normalize: bool = True,
):
    """
    Plot and save a confusion matrix heatmap.

    Args:
        y_true: ground truth labels
        y_pred: predicted labels
        classes: list of class names
        save_dir: directory to save the plot
        normalize: whether to normalize (percentage) the matrix
    """
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".1f" if normalize else "d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=12, fontweight="bold")
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logging.info(f"Confusion matrix saved → {path}")


# ============================================================
# Grad-CAM Visualization
# ============================================================

class GradCAM:
    """
    Grad-CAM: Gradient-weighted Class Activation Mapping.

    Produces a heatmap highlighting which regions of the image most influence
    the model's prediction, enabling visual model interpretability.

    Usage:
        grad_cam = GradCAM(model, target_layer)
        heatmap = grad_cam.generate(input_tensor, class_idx)
        grad_cam.visualize(input_image, heatmap, save_path)
    """

    def __init__(self, model, target_layer):
        """
        Args:
            model: trained CNN model
            target_layer: the convolutional layer to extract Grad-CAM from
        """
        self.model = model
        self.model.eval()
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register forward and backward hooks
        self._register_hooks()

    def _register_hooks(self):
        """Attach hooks to capture activations and gradients."""

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, class_idx=None):
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor: preprocessed image tensor (1, C, H, W)
            class_idx: target class index (None = predicted class)

        Returns:
            heatmap: numpy array (H, W) with values in [0, 1]
        """
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Zero gradients and backpropagate
        self.model.zero_grad()
        target = output[0, class_idx]
        target.backward()

        # Global average pool the gradients
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activations
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam

    @staticmethod
    def visualize(
        image: np.ndarray,
        heatmap: np.ndarray,
        save_path: str = None,
        alpha: float = 0.5,
        title: str = None,
    ):
        """
        Overlay Grad-CAM heatmap on the original image.

        Args:
            image: original image as numpy array (H, W, 3) in [0, 1]
            heatmap: Grad-CAM heatmap (H, W) in [0, 1]
            save_path: path to save the visualization
            alpha: blending factor for overlay
            title: plot title
        """
        import cv2

        # Resize heatmap to match image size
        heatmap_resized = np.uint8(255 * heatmap)
        heatmap_resized = cv2.resize(heatmap_resized, (image.shape[1], image.shape[0]))

        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) / 255.0

        # Overlay
        overlay = alpha * heatmap_colored + (1 - alpha) * image
        overlay = np.clip(overlay, 0, 1)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(image)
        axes[0].set_title("Original", fontsize=12)
        axes[0].axis("off")

        axes[1].imshow(heatmap, cmap="jet")
        axes[1].set_title("Grad-CAM Heatmap", fontsize=12)
        axes[1].axis("off")

        axes[2].imshow(overlay)
        axes[2].set_title("Overlay", fontsize=12)
        axes[2].axis("off")

        if title:
            fig.suptitle(title, fontsize=14, fontweight="bold")

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logging.info(f"Grad-CAM visualization saved → {save_path}")
        plt.close()
