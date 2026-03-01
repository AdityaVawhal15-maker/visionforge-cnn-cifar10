#!/usr/bin/env python3
"""
VisionForge CNN CIFAR-10 — Evaluation Entry Point
==================================================
CLI interface for evaluating trained CNN models on CIFAR-10 test set.

Usage:
    python evaluate.py --model-path outputs/deep_cnn_adam/best_model.pth --model-type deep_cnn
    python evaluate.py --model-path outputs/resnet18_adam/best_model.pth --model-type resnet18
    python evaluate.py --model-path outputs/baseline_adam/best_model.pth --model-type baseline
"""

import argparse
import logging
import os
import sys
import json
import numpy as np
import torch

from utils.helpers import load_config, set_seed, setup_logger, get_device, load_checkpoint
from data.dataset import get_data_loaders, CIFAR10_CLASSES
from models import build_model
from evaluation.evaluator import Evaluator
from utils.visualization import plot_confusion_matrix, GradCAM


def parse_args():
    parser = argparse.ArgumentParser(
        description="VisionForge — Evaluate CNN on CIFAR-10",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate.py --model-path outputs/deep_cnn_adam/best_model.pth --model-type deep_cnn
  python evaluate.py --model-path outputs/resnet18_adam/best_model.pth --model-type resnet18 --grad-cam
        """,
    )
    parser.add_argument("--model-path", type=str, required=True,
                        help="Path to trained model checkpoint (.pth)")
    parser.add_argument("--model-type", type=str, required=True,
                        choices=["baseline", "deep_cnn", "resnet18"],
                        help="Model architecture type")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Directory to save evaluation results")
    parser.add_argument("--grad-cam", action="store_true",
                        help="Generate Grad-CAM visualizations")
    parser.add_argument("--num-gradcam", type=int, default=5,
                        help="Number of Grad-CAM visualizations to generate")
    return parser.parse_args()


def run_grad_cam(model, test_loader, device, model_type, output_dir, num_samples=5):
    """Generate Grad-CAM visualizations for sample test images."""
    logging.info(f"Generating Grad-CAM visualizations for {num_samples} samples...")

    # Get target layer based on model type
    if model_type == "baseline":
        target_layer = model.features[-2]  # Last conv layer
    elif model_type == "deep_cnn":
        target_layer = model.block3[-4]  # Last conv in block3
    elif model_type == "resnet18":
        target_layer = model.layer4[-1].conv2  # Last conv in ResNet
    else:
        logging.warning(f"Grad-CAM not supported for model type: {model_type}")
        return

    grad_cam = GradCAM(model, target_layer)

    # Get some test images
    images, labels = next(iter(test_loader))
    model.eval()

    gradcam_dir = os.path.join(output_dir, "grad_cam")
    os.makedirs(gradcam_dir, exist_ok=True)

    for i in range(min(num_samples, images.size(0))):
        img_tensor = images[i].unsqueeze(0).to(device)
        true_label = CIFAR10_CLASSES[labels[i].item()]

        # Get prediction
        with torch.no_grad():
            output = model(img_tensor)
            pred_idx = output.argmax(dim=1).item()
            pred_label = CIFAR10_CLASSES[pred_idx]
            confidence = torch.softmax(output, dim=1)[0, pred_idx].item()

        # Generate heatmap
        heatmap = grad_cam.generate(img_tensor, class_idx=pred_idx)

        # Denormalize image for visualization
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
        std = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
        img_denorm = images[i] * std + mean
        img_np = img_denorm.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np, 0, 1)

        # Visualize
        save_path = os.path.join(
            gradcam_dir,
            f"gradcam_{i+1}_true_{true_label}_pred_{pred_label}.png"
        )
        GradCAM.visualize(
            img_np, heatmap, save_path=save_path,
            title=f"True: {true_label} | Pred: {pred_label} ({confidence:.1%})"
        )

    logging.info(f"Grad-CAM visualizations saved → {gradcam_dir}")


def main():
    args = parse_args()

    # Load config
    config = load_config(args.config)

    # Output directory
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(args.model_path), "evaluation"
    )
    os.makedirs(output_dir, exist_ok=True)

    # Setup
    setup_logger(log_dir=output_dir, log_file="evaluation.log")
    set_seed(config["project"].get("seed", 42))
    device = get_device()

    logging.info("=" * 70)
    logging.info("  VisionForge CNN CIFAR-10 — Evaluation Pipeline")
    logging.info("=" * 70)
    logging.info(f"  Model:     {args.model_type}")
    logging.info(f"  Checkpoint: {args.model_path}")
    logging.info(f"  Output:    {output_dir}")
    logging.info("=" * 70)

    # Load data
    _, _, test_loader = get_data_loaders(config)

    # Build and load model
    model = build_model(
        name=args.model_type,
        num_classes=config["model"]["num_classes"],
        dropout_rate=config["model"].get("dropout_rate", 0.3),
    )
    model, checkpoint_info = load_checkpoint(model, args.model_path, device=device)
    model.to(device)

    # Evaluate
    evaluator = Evaluator(model, device)
    results = evaluator.evaluate(test_loader)
    evaluator.print_results(results)

    # Plot confusion matrix
    plot_confusion_matrix(
        results["y_true"], results["y_pred"],
        classes=CIFAR10_CLASSES,
        save_dir=output_dir,
    )

    # Save metrics to JSON
    metrics = {
        "model_type": args.model_type,
        "model_path": args.model_path,
        "test_accuracy": float(results["test_accuracy"]),
        "precision": float(results["precision"]),
        "recall": float(results["recall"]),
        "f1_score": float(results["f1_score"]),
        "class_accuracy": {k: float(v) for k, v in results["class_accuracy"].items()},
    }
    metrics_path = os.path.join(output_dir, "evaluation_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logging.info(f"Metrics saved → {metrics_path}")

    # Grad-CAM
    if args.grad_cam:
        run_grad_cam(
            model, test_loader, device, args.model_type,
            output_dir, num_samples=args.num_gradcam,
        )

    logging.info("Evaluation pipeline complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
