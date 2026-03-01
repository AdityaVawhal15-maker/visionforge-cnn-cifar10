"""
VisionForge CNN CIFAR-10 — Training Pipeline
=============================================
Complete training loop with validation, early stopping, checkpointing,
scheduler support, and training history tracking.
"""

import time
import logging
import torch
import torch.nn as nn
from tqdm import tqdm

from utils.helpers import EarlyStopping, save_checkpoint


class Trainer:
    """
    Complete training pipeline for CNN models on CIFAR-10.

    Features:
        - CrossEntropyLoss with label smoothing support
        - Adam / SGD optimizer support
        - CosineAnnealing / StepLR scheduler support
        - Early stopping with best model restoration
        - Model checkpoint saving
        - Per-epoch metric logging
    """

    def __init__(self, model, config, device):
        self.model = model.to(device)
        self.config = config
        self.device = device

        # Training config
        train_cfg = config.get("training", {})
        self.epochs = train_cfg.get("epochs", 100)

        # Loss function
        self.criterion = nn.CrossEntropyLoss()

        # Optimizer
        self.optimizer = self._build_optimizer(train_cfg)

        # Scheduler
        self.scheduler = self._build_scheduler(train_cfg)

        # Early stopping
        es_cfg = train_cfg.get("early_stopping", {})
        self.early_stopping = None
        if es_cfg.get("enabled", True):
            self.early_stopping = EarlyStopping(
                patience=es_cfg.get("patience", 15),
                min_delta=es_cfg.get("min_delta", 0.001),
            )

        # History tracking
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logging.info(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    def _build_optimizer(self, train_cfg):
        """Build optimizer from config."""
        opt_name = train_cfg.get("optimizer", "adam").lower()
        lr = train_cfg.get("learning_rate", 0.001)
        wd = train_cfg.get("weight_decay", 0.0001)

        if opt_name == "sgd":
            momentum = train_cfg.get("momentum", 0.9)
            optimizer = torch.optim.SGD(
                self.model.parameters(), lr=lr, momentum=momentum,
                weight_decay=wd, nesterov=True,
            )
            logging.info(f"Optimizer: SGD (lr={lr}, momentum={momentum}, wd={wd})")
        else:
            optimizer = torch.optim.Adam(
                self.model.parameters(), lr=lr, weight_decay=wd,
            )
            logging.info(f"Optimizer: Adam (lr={lr}, wd={wd})")

        return optimizer

    def _build_scheduler(self, train_cfg):
        """Build learning rate scheduler from config."""
        sched_name = train_cfg.get("scheduler", "cosine").lower()

        if sched_name == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.epochs, eta_min=1e-6,
            )
            logging.info("Scheduler: CosineAnnealingLR")
        elif sched_name == "step":
            step_size = train_cfg.get("step_size", 30)
            gamma = train_cfg.get("gamma", 0.1)
            scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=step_size, gamma=gamma,
            )
            logging.info(f"Scheduler: StepLR (step={step_size}, gamma={gamma})")
        else:
            scheduler = None
            logging.info("Scheduler: None")

        return scheduler

    def train_epoch(self, train_loader):
        """Run one training epoch. Returns (avg_loss, accuracy)."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc="Training", leave=False, ncols=100)
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Metrics
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100.*correct/total:.1f}%")

        avg_loss = running_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    @torch.no_grad()
    def validate(self, val_loader):
        """Run validation. Returns (avg_loss, accuracy)."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in val_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        avg_loss = running_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    def fit(self, train_loader, val_loader, save_dir="outputs"):
        """
        Full training loop with validation, early stopping, and checkpointing.

        Returns:
            history dict with train/val loss and accuracy per epoch
        """
        import os
        os.makedirs(save_dir, exist_ok=True)
        best_val_acc = 0.0

        logging.info(f"Starting training for {self.epochs} epochs")
        logging.info(f"Device: {self.device}")
        logging.info("=" * 70)

        for epoch in range(1, self.epochs + 1):
            start_time = time.time()

            # Train
            train_loss, train_acc = self.train_epoch(train_loader)

            # Validate
            val_loss, val_acc = self.validate(val_loader)

            # Update scheduler
            if self.scheduler is not None:
                self.scheduler.step()

            # Record history
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)

            # Get current LR
            current_lr = self.optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start_time

            logging.info(
                f"Epoch [{epoch:3d}/{self.epochs}] "
                f"| Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% "
                f"| Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% "
                f"| LR: {current_lr:.6f} | Time: {elapsed:.1f}s"
            )

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_checkpoint(
                    self.model, self.optimizer, epoch, val_loss, val_acc,
                    path=os.path.join(save_dir, "best_model.pth"),
                )

            # Early stopping check
            if self.early_stopping is not None:
                self.early_stopping(val_loss, self.model)
                if self.early_stopping.should_stop:
                    logging.info(f"Early stopping at epoch {epoch}")
                    self.early_stopping.restore_best(self.model)
                    break

        logging.info("=" * 70)
        logging.info(f"Training complete! Best validation accuracy: {best_val_acc:.2f}%")

        # Save final model
        save_checkpoint(
            self.model, self.optimizer, epoch, val_loss, val_acc,
            path=os.path.join(save_dir, "final_model.pth"),
        )

        return self.history
