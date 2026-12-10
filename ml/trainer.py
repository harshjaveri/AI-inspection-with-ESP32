"""
Trainer — Low-level training loop with early stopping.

Handles the epoch-by-epoch training and validation cycle.
Reports progress via an optional callback so the UI can show a progress bar.
"""

from __future__ import annotations

import copy
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.logging_config import get_logger
from models.data_models import TrainingConfig

logger = get_logger(__name__)


class Trainer:
    """
    Low-level training loop with:
    - Cross-entropy loss
    - Adam optimizer
    - ReduceLROnPlateau scheduler
    - Early stopping
    - Best-model checkpointing (in memory)
    """

    def __init__(
        self,
        model: nn.Module,
        device: str,
        config: TrainingConfig,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.config = config

        # Loss function
        self.criterion = nn.CrossEntropyLoss()

        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=3,
        )

        # Early stopping state
        self.best_val_loss = float("inf")
        self.best_model_state = None
        self.patience_counter = 0
        self.best_epoch = 0

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        progress_callback: Optional[Callable] = None,
    ) -> dict:
        """
        Train the model with early stopping.

        Args:
            train_loader: Training data.
            val_loader: Validation data.
            progress_callback: Optional callback called each epoch with:
                (epoch, total_epochs, train_loss, val_loss, val_acc, message)

        Returns:
            Training history dict:
            {
                "train_loss": [float, ...],
                "val_loss": [float, ...],
                "val_accuracy": [float, ...],
                "best_epoch": int,
                "best_val_loss": float,
            }
        """
        history = {
            "train_loss": [],
            "val_loss": [],
            "val_accuracy": [],
            "best_epoch": 0,
            "best_val_loss": float("inf"),
        }

        epochs = self.config.epochs
        patience = self.config.patience

        logger.info(
            "Starting training: %d epochs, patience=%d, lr=%.4f, device=%s",
            epochs, patience, self.config.learning_rate, self.device,
        )

        for epoch in range(1, epochs + 1):
            # Train
            train_loss = self._train_epoch(train_loader)

            # Validate
            val_loss, val_acc = self._validate_epoch(val_loader)

            # Record history
            history["train_loss"].append(round(train_loss, 4))
            history["val_loss"].append(round(val_loss, 4))
            history["val_accuracy"].append(round(val_acc, 4))

            # Learning rate scheduling
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]["lr"]

            # Early stopping check
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                self.best_epoch = epoch
                self.patience_counter = 0
                marker = "*"
            else:
                self.patience_counter += 1
                marker = ""

            # Log progress
            msg = (
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f} | "
                f"LR: {current_lr:.6f} {marker}"
            )
            logger.info(msg)

            # Progress callback for UI
            if progress_callback:
                progress_callback(
                    epoch, epochs, train_loss, val_loss, val_acc, msg
                )

            # Early stopping
            if self.patience_counter >= patience:
                logger.info(
                    "Early stopping at epoch %d (patience=%d). "
                    "Best epoch was %d with val_loss=%.4f",
                    epoch, patience, self.best_epoch, self.best_val_loss,
                )
                break

        # Restore best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info("Restored best model from epoch %d", self.best_epoch)

        history["best_epoch"] = self.best_epoch
        history["best_val_loss"] = round(self.best_val_loss, 4)

        return history

    def _train_epoch(self, loader: DataLoader) -> float:
        """Run one training epoch. Returns average loss."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for images, labels in loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def _validate_epoch(self, loader: DataLoader) -> tuple[float, float]:
        """Run one validation epoch. Returns (avg_loss, accuracy)."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        num_batches = 0

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item()
                num_batches += 1

                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_loss = total_loss / max(num_batches, 1)
        accuracy = correct / max(total, 1)
        return avg_loss, accuracy

    def get_best_model_state(self) -> dict | None:
        """Return the state dict of the best model found during training."""
        return self.best_model_state
