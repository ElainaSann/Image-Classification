"""ImageFolder-compatible dataset loading, augmentation, and train/val splitting."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from backend.config import ALLOWED_IMAGE_EXTENSIONS
from backend.engine.architectures import get_normalization_params


class TransformSubset(Dataset):
    """Wrap a Subset so train and validation splits can apply distinct transforms."""

    def __init__(self, subset: Subset, transform: transforms.Compose) -> None:
        self.subset = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int):
        image, label = self.subset[idx]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


@dataclass
class PreparedDataLoaders:
    train_loader: DataLoader
    val_loader: DataLoader
    class_names: list[str]
    num_classes: int
    total_images: int
    train_count: int
    val_count: int
    norm_mean: list[float]
    norm_std: list[float]


def build_transforms(
    image_size: int,
    norm_mean: list[float],
    norm_std: list[float],
) -> tuple[transforms.Compose, transforms.Compose]:
    """Create training (with augmentation) and evaluation transforms."""
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_mean, std=norm_std),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_mean, std=norm_std),
        ]
    )
    return train_transform, eval_transform


def build_inference_transform(
    image_size: int,
    norm_mean: list[float],
    norm_std: list[float],
) -> transforms.Compose:
    """Return the exact preprocessing transform used during validation and inference."""
    _, eval_transform = build_transforms(image_size, norm_mean, norm_std)
    return eval_transform


def _is_valid_file(path: str) -> bool:
    return Path(path).suffix.lower() in ALLOWED_IMAGE_EXTENSIONS


def prepare_dataloaders(
    dataset_dir: Path,
    architecture: str,
    image_size: int = 224,
    batch_size: int = 16,
    train_split: float = 0.8,
    seed: int = 42,
    use_cuda: bool = False,
) -> PreparedDataLoaders:
    """Load an ImageFolder dataset and return deterministic train/val DataLoaders."""
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise ValueError(f"Dataset directory does not exist: {dataset_dir.name}")

    base_dataset = datasets.ImageFolder(
        root=str(dataset_dir),
        is_valid_file=_is_valid_file,
    )

    class_names = list(base_dataset.classes)
    num_classes = len(class_names)
    total_images = len(base_dataset)

    if num_classes < 2:
        raise ValueError("Dataset must contain at least 2 class folders with valid images.")
    if total_images < 4:
        raise ValueError("Dataset must contain at least 4 valid images to split train and validation.")

    # Compute train/validation split safely
    split_ratio = min(max(float(train_split), 0.5), 0.95)
    train_count = max(1, int(round(total_images * split_ratio)))
    val_count = total_images - train_count
    if val_count < 1:
        val_count = 1
        train_count = total_images - 1

    generator = torch.Generator().manual_seed(int(seed))
    indices = torch.randperm(total_images, generator=generator).tolist()
    train_indices = indices[:train_count]
    val_indices = indices[train_count:]

    norm_mean, norm_std = get_normalization_params(architecture)
    train_tf, eval_tf = build_transforms(image_size, norm_mean, norm_std)

    train_subset = TransformSubset(Subset(base_dataset, train_indices), train_tf)
    val_subset = TransformSubset(Subset(base_dataset, val_indices), eval_tf)

    effective_batch_size = max(1, min(int(batch_size), train_count))
    val_batch_size = max(1, min(int(batch_size), val_count))

    # num_workers=0 ensures low RAM footprint and reliable Windows/CPU compatibility
    train_loader = DataLoader(
        train_subset,
        batch_size=effective_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )

    return PreparedDataLoaders(
        train_loader=train_loader,
        val_loader=val_loader,
        class_names=class_names,
        num_classes=num_classes,
        total_images=total_images,
        train_count=train_count,
        val_count=val_count,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
