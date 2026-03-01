"""
VisionForge CNN CIFAR-10 — Evaluation Pipeline
===============================================
Test evaluation with per-class metrics, confusion matrix, and summary.
"""

import logging
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from data.dataset import CIFAR10_CLASSES


class Evaluator:
    """
    Complete evaluation pipeline for trained CNN models.

    Computes:
        - Overall test accuracy
        - Per-class accuracy breakdown
        - Precision, Recall, F1-score (macro & per-class)
        - Confusion matrix data
    """

    def __init__(self, model, device, classes=None):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.classes = classes or CIFAR10_CLASSES

    @torch.no_grad()
    def evaluate(self, test_loader):
        """
        Run full evaluation on test set.

        Returns:
            results dict with all metrics, y_true, y_pred
        """
        all_labels = []
        all_predictions = []
        all_probabilities = []

        logging.info("Running evaluation on test set...")
        for images, labels in tqdm(test_loader, desc="Evaluating", leave=False, ncols=100):
            images = images.to(self.device)
            outputs = self.model(images)
            probabilities = torch.softmax(outputs, dim=1)

            _, predicted = outputs.max(1)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

        y_true = np.array(all_labels)
        y_pred = np.array(all_predictions)
        y_prob = np.array(all_probabilities)

        # Overall metrics
        test_acc = accuracy_score(y_true, y_pred) * 100
        precision = precision_score(y_true, y_pred, average="macro") * 100
        recall = recall_score(y_true, y_pred, average="macro") * 100
        f1 = f1_score(y_true, y_pred, average="macro") * 100

        # Per-class accuracy
        class_acc = {}
        for i, cls_name in enumerate(self.classes):
            mask = y_true == i
            if mask.sum() > 0:
                class_acc[cls_name] = (y_pred[mask] == i).mean() * 100

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)

        results = {
            "test_accuracy": test_acc,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "class_accuracy": class_acc,
            "confusion_matrix": cm,
            "y_true": y_true,
            "y_pred": y_pred,
            "y_prob": y_prob,
        }

        return results

    def print_results(self, results):
        """Print formatted evaluation results."""
        print("\n" + "=" * 70)
        print("                    EVALUATION RESULTS")
        print("=" * 70)
        print(f"\n  Overall Test Accuracy:  {results['test_accuracy']:.2f}%")
        print(f"  Macro Precision:       {results['precision']:.2f}%")
        print(f"  Macro Recall:          {results['recall']:.2f}%")
        print(f"  Macro F1-Score:        {results['f1_score']:.2f}%")

        print("\n" + "-" * 70)
        print("  CLASS-WISE ACCURACY BREAKDOWN")
        print("-" * 70)
        print(f"  {'Class':<15} {'Accuracy':>10}")
        print(f"  {'─' * 15} {'─' * 10}")
        for cls_name, acc in results["class_accuracy"].items():
            bar = "█" * int(acc / 5) + "░" * (20 - int(acc / 5))
            print(f"  {cls_name:<15} {acc:>8.2f}%  {bar}")

        print("\n" + "-" * 70)
        print("  DETAILED CLASSIFICATION REPORT")
        print("-" * 70)
        report = classification_report(
            results["y_true"], results["y_pred"],
            target_names=self.classes, digits=4,
        )
        print(report)
        print("=" * 70)

        logging.info(f"Test Accuracy: {results['test_accuracy']:.2f}%")
