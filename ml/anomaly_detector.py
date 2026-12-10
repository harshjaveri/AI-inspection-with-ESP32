"""
Small-Data Anomaly Detector — Patch Distribution Modeling (PaDiM / PatchCore).

Enables unsupervised visual inspection:
- Learns solely from GOOD images (no defect samples needed for training).
- Uses multi-scale feature embeddings from a pretrained CNN backbone (ResNet18).
- Computes pixel-level anomaly heatmaps and image-level anomaly scores.
- Runs purely locally on CPU or CUDA without cloud vision APIs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Callable
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import timm
from scipy.ndimage import gaussian_filter

from config.logging_config import get_logger
from ml.base_model import BaseInspectionModel
from models.data_models import PredictionResult

logger = get_logger(__name__)


class PatchAnomalyDetector(BaseInspectionModel):
    """
    Local small-data visual anomaly detector based on multi-scale patch embeddings.
    Extracts features from intermediate backbone layers, models normal feature
    distributions, and calculates spatial anomaly heatmaps.
    """

    def __init__(
        self,
        backbone_name: str = "resnet18",
        image_size: int = 224,
        device: str = "cpu",
        reduced_dim: int = 100,
        threshold: float = 0.50,
    ) -> None:
        self.backbone_name = backbone_name
        self.image_size = image_size
        self.device = torch.device(device if torch.cuda.is_available() and device != "cpu" else "cpu")
        self.reduced_dim = reduced_dim
        self.threshold = threshold

        # Initialize backbone
        self.backbone = timm.create_model(backbone_name, pretrained=True, features_only=True)
        self.backbone.to(self.device)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Transform
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Fitted distribution parameters
        self.mean: Optional[torch.Tensor] = None        # (reduced_dim, H_patch, W_patch)
        self.inv_cov: Optional[torch.Tensor] = None    # (H_patch, W_patch, reduced_dim, reduced_dim)
        self.proj_indices: Optional[torch.Tensor] = None
        self.min_score: float = 0.0
        self.max_score: float = 1.0
        self.is_fitted: bool = False

    @property
    def model_type(self) -> str:
        return "anomaly"

    def _extract_patch_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract and concatenate multi-scale feature maps from layers 1, 2, 3.
        Returns tensor of shape (batch, total_channels, H_patch, W_patch).
        """
        features = self.backbone(x)
        # Select layers (index 1, 2, 3 correspond to layer1, layer2, layer3 in resnet)
        selected = features[1:4] if len(features) >= 4 else features[:3]

        target_h, target_w = selected[0].shape[-2:]
        resized_features = []
        for feat in selected:
            if feat.shape[-2:] != (target_h, target_w):
                feat = F.interpolate(feat, size=(target_h, target_w), mode="bilinear", align_corners=False)
            resized_features.append(feat)

        concat_features = torch.cat(resized_features, dim=1)  # (B, C, H, W)
        return concat_features

    def fit(
        self,
        good_image_paths: list[Path],
        progress_callback: Optional[Callable[[float, str], None]] = None,
        batch_size: int = 8,
    ) -> dict:
        """
        Train anomaly model on GOOD images.
        """
        if not good_image_paths:
            raise ValueError("Cannot fit anomaly detector without training images.")

        logger.info("Fitting anomaly detector on %d GOOD images...", len(good_image_paths))
        all_features: list[torch.Tensor] = []

        total = len(good_image_paths)
        for i in range(0, total, batch_size):
            batch_paths = good_image_paths[i : i + batch_size]
            tensors = []
            for p in batch_paths:
                try:
                    with Image.open(p) as img:
                        tensors.append(self.transform(img.convert("RGB")))
                except Exception as e:
                    logger.warning("Skipping unreadable training image %s: %e", p, e)

            if not tensors:
                continue

            batch_tensor = torch.stack(tensors).to(self.device)
            with torch.no_grad():
                feats = self._extract_patch_features(batch_tensor)  # (B, C, H, W)
                all_features.append(feats.cpu())

            if progress_callback:
                progress = min(0.8, (i + len(batch_paths)) / total * 0.8)
                progress_callback(progress, f"Extracting patch features ({i + len(batch_paths)}/{total})...")

        if not all_features:
            raise ValueError("No valid images could be processed for training.")

        features_tensor = torch.cat(all_features, dim=0)  # (N, C, H, W)
        N, C, H, W = features_tensor.shape

        # Randomly select a subset of feature dimensions (PaDiM dimension reduction)
        torch.manual_seed(42)
        dim = min(self.reduced_dim, C)
        self.proj_indices = torch.randperm(C)[:dim]
        reduced_features = features_tensor[:, self.proj_indices, :, :]  # (N, dim, H, W)

        if progress_callback:
            progress_callback(0.85, "Modeling patch normal distributions...")

        # Compute mean per patch location
        self.mean = torch.mean(reduced_features, dim=0)  # (dim, H, W)

        # Compute covariance matrix per patch location: (H, W, dim, dim)
        inv_cov_list = []
        identity = torch.eye(dim) * 0.01  # regularization for numerical stability

        for h in range(H):
            row_inv = []
            for w in range(W):
                patch_samples = reduced_features[:, :, h, w]  # (N, dim)
                centered = patch_samples - self.mean[:, h, w].unsqueeze(0)
                if N > 1:
                    cov = (centered.T @ centered) / (N - 1) + identity
                else:
                    cov = identity
                inv = torch.linalg.inv(cov)
                row_inv.append(inv)
            inv_cov_list.append(torch.stack(row_inv))

        self.inv_cov = torch.stack(inv_cov_list)  # (H, W, dim, dim)
        self.is_fitted = True

        # Calibrate baseline min/max scores across training samples
        if progress_callback:
            progress_callback(0.95, "Calibrating anomaly score baseline...")

        train_scores = []
        for feat in reduced_features:
            score, _ = self._compute_score_and_map(feat.unsqueeze(0))
            train_scores.append(score)

        if train_scores:
            self.min_score = float(np.min(train_scores))
            # Set baseline max with safety margin
            self.max_score = float(np.max(train_scores) * 2.0 + 1e-4)

        if progress_callback:
            progress_callback(1.0, "Anomaly detector training complete")

        logger.info(
            "Anomaly detector fitted: %d samples, %dx%d patches, baseline range [%.2f, %.2f]",
            N, H, W, self.min_score, self.max_score,
        )
        return {
            "num_samples": N,
            "patch_resolution": [H, W],
            "reduced_dim": dim,
            "min_score": self.min_score,
            "max_score": self.max_score,
        }

    def _compute_score_and_map(self, feat_1_c_h_w: torch.Tensor) -> tuple[float, np.ndarray]:
        """
        Compute Mahalanobis distance map and image-level anomaly score.
        """
        _, C, H, W = feat_1_c_h_w.shape

        feat = feat_1_c_h_w.squeeze(0).cpu()  # (dim, H, W)
        mean = self.mean.cpu()                # (dim, H, W)
        inv_cov = self.inv_cov.cpu()          # (H, W, dim, dim)

        # Vectorized Mahalanobis distance across all (H, W) patches in parallel
        diff = (feat - mean).permute(1, 2, 0)  # (H, W, dim)
        dist = torch.matmul(diff.unsqueeze(-2), torch.matmul(inv_cov, diff.unsqueeze(-1))).squeeze(-1).squeeze(-1)
        dist_map = torch.sqrt(torch.clamp(dist, min=0.0))

        # Upsample distance map to original image resolution
        dist_map_4d = dist_map.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        upsampled = F.interpolate(
            dist_map_4d, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
        ).squeeze().numpy()

        # Gaussian smoothing
        smoothed = gaussian_filter(upsampled, sigma=4.0)

        # Image score: 99th percentile of patch distances
        raw_score = float(np.percentile(smoothed, 99))
        return raw_score, smoothed

    def predict_image(self, pil_image: Image.Image) -> PredictionResult:
        """
        Run anomaly inspection on a single PIL Image.
        """
        if not self.is_fitted:
            raise RuntimeError("AnomalyDetector must be trained/fitted before running inference.")

        tensor = self.transform(pil_image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self._extract_patch_features(tensor)
            reduced_feat = feat[:, self.proj_indices, :, :]

        raw_score, raw_heatmap = self._compute_score_and_map(reduced_feat)

        # Normalize score into [0.0, 1.0]
        denom = max(self.max_score - self.min_score, 1e-4)
        normalized_score = float(np.clip((raw_score - self.min_score) / denom, 0.0, 1.0))

        # Classify decision
        is_bad = normalized_score >= self.threshold
        label = "BAD" if is_bad else "GOOD"
        confidence = normalized_score if is_bad else (1.0 - normalized_score)

        probabilities = {
            "GOOD": round(1.0 - normalized_score, 4),
            "BAD": round(normalized_score, 4),
        }

        # Normalize heatmap to [0.0, 1.0]
        h_min, h_max = float(raw_heatmap.min()), float(raw_heatmap.max())
        norm_heatmap = (raw_heatmap - h_min) / max(h_max - h_min, 1e-5)

        return PredictionResult(
            label=label,
            confidence=round(confidence, 4),
            probabilities=probabilities,
            anomaly_score=round(normalized_score, 4),
            heatmap=norm_heatmap.tolist(),
        )

    def generate_heatmap(self, pil_image: Image.Image) -> Optional[np.ndarray]:
        """Generate (H, W) spatial anomaly heatmap in [0.0, 1.0]."""
        res = self.predict_image(pil_image)
        if res.heatmap:
            return np.array(res.heatmap, dtype=np.float32)
        return None

    def save(self, checkpoint_path: Path) -> None:
        """Save fitted model state to disk."""
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "backbone_name": self.backbone_name,
            "image_size": self.image_size,
            "reduced_dim": self.reduced_dim,
            "threshold": self.threshold,
            "min_score": self.min_score,
            "max_score": self.max_score,
            "mean": self.mean,
            "inv_cov": self.inv_cov,
            "proj_indices": self.proj_indices,
            "is_fitted": self.is_fitted,
        }
        torch.save(state, checkpoint_path)
        logger.info("Saved anomaly detector state to %s", checkpoint_path)

    @classmethod
    def from_checkpoint(cls, checkpoint_path: Path, device: str = "cpu") -> PatchAnomalyDetector:
        """Load fitted anomaly detector from disk."""
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = cls(
            backbone_name=state.get("backbone_name", "resnet18"),
            image_size=state.get("image_size", 224),
            device=device,
            reduced_dim=state.get("reduced_dim", 100),
            threshold=state.get("threshold", 0.50),
        )
        model.min_score = state.get("min_score", 0.0)
        model.max_score = state.get("max_score", 1.0)
        model.mean = state.get("mean")
        model.inv_cov = state.get("inv_cov")
        model.proj_indices = state.get("proj_indices")
        model.is_fitted = state.get("is_fitted", False)
        return model
