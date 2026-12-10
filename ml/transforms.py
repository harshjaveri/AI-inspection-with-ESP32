"""
Image transforms for training and inference.

Training transforms include augmentation to improve generalization.
Validation/inference transforms are deterministic (no randomness).

All transforms normalize to ImageNet statistics since we use
pretrained backbones.
"""

from __future__ import annotations

from torchvision import transforms


# ImageNet normalization constants (used by all pretrained timm models)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Robust training augmentations for cross-brand pen generalization.

    Pipeline:
    1. RandomResizedCrop — distance and tip zoom-in invariance
    2. RandomHorizontalFlip — left/right invariance
    3. RandomVerticalFlip — inverted orientation invariance
    4. RandomRotation — angle invariance
    5. RandomGrayscale — forces model to learn pen tip geometry rather than brand color
    6. ColorJitter — broad hue/saturation sweep for various brand colors
    7. GaussianBlur — camera focus and motion blur tolerance
    8. ToTensor + Normalize — ImageNet statistics
    """
    return transforms.Compose([
        transforms.Resize((image_size + 48, image_size + 48)),
        transforms.RandomResizedCrop(
            image_size,
            scale=(0.65, 1.0),
            ratio=(0.8, 1.25),
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=30),
        transforms.RandomGrayscale(p=0.35),
        transforms.ColorJitter(
            brightness=0.35,
            contrast=0.35,
            saturation=0.35,
            hue=0.3,
        ),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Deterministic transforms for validation and inference.

    Pipeline:
    1. Resize — fit to target size
    2. CenterCrop — consistent framing
    3. ToTensor — convert to [0, 1] float tensor
    4. Normalize — ImageNet statistics
    """
    return transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_inference_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Transforms for single-image inference.
    Same as validation transforms.
    """
    return get_val_transforms(image_size)
