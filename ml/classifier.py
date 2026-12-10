"""
Binary Image Classifier — Transfer-learning model.

Uses a pretrained backbone (e.g. ResNet18) from the `timm` library
with a custom classification head for GOOD vs BAD.

Why transfer learning?
- Works with small datasets (50–200 images per class)
- Converges fast (10–20 epochs)
- Leverages features learned from ImageNet
"""

from __future__ import annotations

from pathlib import Path

import timm
import torch
import torch.nn as nn

from config.logging_config import get_logger

logger = get_logger(__name__)


class BinaryClassifier(nn.Module):
    """
    Transfer-learning binary classifier.

    Architecture:
        Pretrained Backbone (frozen or fine-tuned)
            → Global Average Pooling
            → Dropout
            → Linear(features → 2)

    Supports any backbone available in the `timm` library.
    """

    def __init__(
        self,
        backbone: str = "resnet18",
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        """
        Args:
            backbone: timm model name (e.g. 'resnet18', 'efficientnet_b0').
            num_classes: Number of output classes (default 2 for GOOD/BAD).
            pretrained: Whether to load pretrained ImageNet weights.
            dropout: Dropout rate before final linear layer.
        """
        super().__init__()

        self.backbone_name = backbone
        self.num_classes = num_classes

        # Create backbone with timm — num_classes=0 removes the original head
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,  # remove classification head
        )

        # Get the feature dimension of the backbone
        self.num_features = self.backbone.num_features

        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.num_features, num_classes),
        )

        logger.info(
            "BinaryClassifier created: backbone=%s, features=%d, "
            "classes=%d, pretrained=%s",
            backbone, self.num_features, num_classes, pretrained,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, 3, H, W).

        Returns:
            Logits tensor of shape (batch, num_classes).
        """
        features = self.backbone(x)           # (batch, num_features)
        logits = self.classifier(features)    # (batch, num_classes)
        return logits

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters (only train the head)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        logger.info("Backbone frozen — only classifier head will be trained")

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("Backbone unfrozen — all parameters will be trained")

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        backbone: str = "resnet18",
        num_classes: int = 2,
        device: str = "cpu",
    ) -> BinaryClassifier:
        """
        Load a trained classifier from a saved state dict.

        Args:
            checkpoint_path: Path to the .pt file.
            backbone: Architecture name (must match the saved model).
            num_classes: Must match the saved model.
            device: Device to load the model onto.

        Returns:
            The loaded BinaryClassifier.
        """
        model = cls(
            backbone=backbone,
            num_classes=num_classes,
            pretrained=False,  # we'll load our own weights
        )
        state_dict = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        logger.info("Loaded model from %s onto %s", checkpoint_path, device)
        return model
