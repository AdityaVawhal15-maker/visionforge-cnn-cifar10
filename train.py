#!/usr/bin/env python3
"""
VisionForge CNN CIFAR-10 — Training Entry Point
================================================
CLI interface for training CNN models on CIFAR-10.

Usage:
    python train.py                                    # Train with default config
    python train.py --model deep_cnn --epochs 50       # Override model and epochs
    python train.py --model resnet18 --optimizer sgd    # ResNet18 with SGD
    python train.py --config configs/custom.yaml        # Use custom config
"""

import argparse
import json
import logging
import os
import sys

from utils.helpers import load_config, set_seed, setup_logger, get_device
from data.dataset import get_data_loaders
from models import build_model
from training.trainer import Trainer
from utils.visualization import plot_training_curves


def parse_args():
    parser = argparse.ArgumentParser(
        description="VisionForge — Train CNN on CIFAR-10",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train.py --model baseline --epochs 30
  python train.py --model deep_cnn --optimizer adam --lr 0.001
  python train.py --model resnet18 --optimizer sgd --lr 0.01
  python train.py --config configs/default_config.yaml
        """,
    )
    parser.add_argument("--config", type=str, default="configs/default_config.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--model", type=str, choices=["baseline", "deep_cnn", "resnet18"],
                        help="Model architecture (overrides config)")
    parser.add_argument("--optimizer", type=str, choices=["adam", "sgd"],
                        help="Optimizer (overrides config)")
    parser.add_argument("--lr", type=float, help="Learning rate (overrides config)")
    parser.add_argument("--epochs", type=int, help="Number of epochs (overrides config)")
    parser.add_argument("--batch_size", type=int, help="Batch size (overrides config)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for checkpoints and logs")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (overrides config)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load config
    config = load_config(args.config)

    # Apply CLI overrides
    if args.model:
        config["model"]["name"] = args.model
    if args.optimizer:
        config["training"]["optimizer"] = args.optimizer
    if args.lr:
        config["training"]["learning_rate"] = args.lr
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["data"]["batch_size"] = args.batch_size
    if args.seed:
        config["project"]["seed"] = args.seed

    # Determine output directory
    model_name = config["model"]["name"]
    optimizer_name = config["training"]["optimizer"]
    output_dir = args.output_dir or os.path.join(
        config["project"]["output_dir"], f"{model_name}_{optimizer_name}"
    )
    os.makedirs(output_dir, exist_ok=True)

    # Setup
    setup_logger(log_dir=output_dir)
    seed = config["project"].get("seed", 42)
    set_seed(seed)
    device = get_device()

    logging.info("=" * 70)
    logging.info("  VisionForge CNN CIFAR-10 — Training Pipeline")
    logging.info("=" * 70)
    logging.info(f"  Model:     {model_name}")
    logging.info(f"  Optimizer: {optimizer_name}")
    logging.info(f"  LR:        {config['training']['learning_rate']}")
    logging.info(f"  Epochs:    {config['training']['epochs']}")
    logging.info(f"  Batch:     {config['data']['batch_size']}")
    logging.info(f"  Output:    {output_dir}")
    logging.info("=" * 70)

    # Data
    train_loader, val_loader, _ = get_data_loaders(config)

    # Model
    model = build_model(
        name=model_name,
        num_classes=config["model"]["num_classes"],
        dropout_rate=config["model"].get("dropout_rate", 0.3),
    )

    # Train
    trainer = Trainer(model, config, device)
    history = trainer.fit(train_loader, val_loader, save_dir=output_dir)

    # Plot training curves
    plot_training_curves(history, save_dir=output_dir)

    # Save training history
    history_serializable = {
        k: [float(v) for v in vals] for k, vals in history.items()
    }
    history_path = os.path.join(output_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history_serializable, f, indent=2)
    logging.info(f"Training history saved → {history_path}")

    # Save config used
    import yaml
    config_path = os.path.join(output_dir, "config_used.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    logging.info(f"Config saved → {config_path}")

    logging.info("Training pipeline complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
