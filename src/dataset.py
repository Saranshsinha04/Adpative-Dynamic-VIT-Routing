"""
Dataset loading and deterministic subset selection for CIFAR-10.
"""

from typing import Tuple, List, Dict, Optional
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import torchvision.transforms as transforms


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def get_cifar10_transforms(train: bool = True) -> transforms.Compose:
    """
    Return standard CIFAR-10 transformations.
    Evaluation / depth-sweep MUST have no random augmentations.

    Args:
        train: If True, include RandomCrop and RandomHorizontalFlip for model training.
               If False, deterministic ToTensor and Normalize only.

    Returns:
        torchvision transforms.Compose object.
    """
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])


class CIFAR10WithIndex(Dataset):
    """
    Wrapper around CIFAR-10 dataset that additionally yields the original dataset index.
    """

    def __init__(self, base_dataset: torchvision.datasets.CIFAR10):
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, int]:
        image, label = self.base_dataset[index]
        return image, label, index


def get_cifar10_dataset(
    root: str = "data/raw",
    train: bool = True,
    download: bool = True,
    augment: bool = False,
) -> CIFAR10WithIndex:
    """
    Download and instantiate CIFAR-10 wrapped with sample indices.

    Args:
        root: Directory to download/load CIFAR-10 data.
        train: Whether to load train split (True) or test split (False).
        download: Automatically download if not present.
        augment: Whether to apply data augmentation.

    Returns:
        CIFAR10WithIndex instance.
    """
    transform = get_cifar10_transforms(train=augment)
    base_dataset = torchvision.datasets.CIFAR10(
        root=root,
        train=train,
        download=download,
        transform=transform,
    )
    return CIFAR10WithIndex(base_dataset)


def select_balanced_subset(
    dataset: CIFAR10WithIndex,
    images_per_class: int = 10,
    seed: int = 42,
) -> Tuple[Subset, List[int], List[int]]:
    """
    Deterministically select a balanced subset of images across all 10 CIFAR-10 classes.

    Args:
        dataset: CIFAR-10 dataset (with index).
        images_per_class: Number of images per class (default 10 -> 100 total).
        seed: Random seed for deterministic selection.

    Returns:
        Tuple of:
          - Subset dataset
          - List of selected original CIFAR-10 indices
          - List of class labels for selected indices
    """
    rng = np.random.RandomState(seed)

    # CIFAR-10 targets are directly accessible via base_dataset.targets
    targets = np.array(dataset.base_dataset.targets)
    num_classes = len(CIFAR10_CLASSES)

    selected_indices: List[int] = []
    selected_labels: List[int] = []

    for class_idx in range(num_classes):
        class_indices = np.where(targets == class_idx)[0]
        # Deterministically shuffle indices of this class
        shuffled = rng.permutation(class_indices)
        chosen = shuffled[:images_per_class]
        selected_indices.extend(chosen.tolist())
        selected_labels.extend([class_idx] * images_per_class)

    # Sort indices or keep in class-balanced order
    subset = Subset(dataset, selected_indices)
    return subset, selected_indices, selected_labels


def get_evaluation_dataloader(
    root: str = "data/raw",
    train_split: bool = True,
    images_per_class: int = 10,
    batch_size: int = 32,
    seed: int = 42,
) -> Tuple[DataLoader, List[int], List[int]]:
    """
    Prepare the deterministic evaluation DataLoader for depth sweeps.
    Guarantees no augmentation and balanced class representation.

    Args:
        root: Data root directory.
        train_split: If True, sample from train split; if False, sample from test split.
        images_per_class: Number of samples per class.
        batch_size: Evaluation batch size.
        seed: Random seed.

    Returns:
        Tuple of (DataLoader, selected_indices, selected_labels).
    """
    dataset = get_cifar10_dataset(
        root=root,
        train=train_split,
        download=True,
        augment=False,  # Strict requirement: NO augmentation during evaluation
    )
    subset, indices, labels = select_balanced_subset(
        dataset=dataset,
        images_per_class=images_per_class,
        seed=seed,
    )
    dataloader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,  # Strict requirement: Deterministic sequential order
        num_workers=0,  # Avoid multiprocess ordering quirks
        pin_memory=torch.cuda.is_available(),
    )
    return dataloader, indices, labels
