"""
Evaluator — Compute classification metrics on a test set.

Runs the model on every sample in the test loader and computes:
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
"""

from __future__ import annotations

import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)

from config.logging_config import get_logger
from models.data_models import TrainingMetrics

logger = get_logger(__name__)


class Evaluator:
    """Compute classification metrics on a held-out test set."""

    def evaluate(
        self,
        model: torch.nn.Module,
        test_loader: torch.utils.data.DataLoader,
        device: str = "cpu",
        class_to_idx: dict[str, int] | None = None,
    ) -> TrainingMetrics:
        """
        Run model on the test set and compute defect-specific metrics.

        Args:
            model: The trained classifier.
            test_loader: DataLoader for the test split.
            device: Device to run inference on.
            class_to_idx: Mapping of class names to index (e.g. {'bad': 0, 'good': 1}).

        Returns:
            TrainingMetrics with accuracy, precision (BAD), recall (BAD), F1 (BAD),
            ROC-AUC (BAD), and [[TN, FP], [FN, TP]] confusion matrix where Positive = BAD.
        """
        model.eval()
        model.to(device)

        # Resolve class indices
        if class_to_idx is None and hasattr(test_loader.dataset, "class_to_idx"):
            class_to_idx = test_loader.dataset.class_to_idx

        bad_idx = 0
        good_idx = 1
        if class_to_idx:
            for name, idx in class_to_idx.items():
                if name.lower() == "bad":
                    bad_idx = idx
                elif name.lower() == "good":
                    good_idx = idx

        all_preds: list[int] = []
        all_labels: list[int] = []
        all_bad_probs: list[float] = []  # probability of defect (BAD) class for ROC-AUC

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)

                all_preds.extend(predicted.cpu().numpy().tolist())
                all_labels.extend(labels.cpu().numpy().tolist())
                # Probability of defect class (BAD) for defect ROC-AUC
                all_bad_probs.extend(probs[:, bad_idx].cpu().numpy().tolist())

        # Compute metrics with BAD as positive class
        acc = accuracy_score(all_labels, all_preds)
        prec = precision_score(
            all_labels, all_preds, pos_label=bad_idx, average="binary", zero_division=0
        )
        rec = recall_score(
            all_labels, all_preds, pos_label=bad_idx, average="binary", zero_division=0
        )
        f1 = f1_score(
            all_labels, all_preds, pos_label=bad_idx, average="binary", zero_division=0
        )

        # Confusion matrix ordered [good_idx, bad_idx] so:
        # Row 0: True GOOD, Row 1: True BAD
        # Col 0: Pred GOOD, Col 1: Pred BAD
        # Result is canonical [[TN, FP], [FN, TP]] where Positive = BAD defect
        cm = confusion_matrix(
            all_labels, all_preds, labels=[good_idx, bad_idx]
        ).tolist()

        # ROC-AUC requires binary labels where 1 = Positive (BAD) and 0 = Negative (GOOD)
        binary_labels = [1 if y == bad_idx else 0 for y in all_labels]
        try:
            auc = roc_auc_score(binary_labels, all_bad_probs)
        except ValueError:
            auc = 0.0  # single-class test set — AUC undefined

        metrics = TrainingMetrics(
            accuracy=round(acc, 4),
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1_score=round(f1, 4),
            roc_auc=round(auc, 4),
            confusion_matrix=cm,
        )

        logger.info(
            "Evaluation complete (Defect Class: BAD): acc=%.4f, prec=%.4f, rec=%.4f, f1=%.4f, auc=%.4f",
            acc, prec, rec, f1, auc,
        )
        logger.info("Confusion matrix [[TN, FP], [FN, TP]]: %s", cm)

        return metrics
