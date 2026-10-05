"""
Training module for the Reference Vision Transformer on CIFAR-10.
"""

import os
import time
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torchvision
from tqdm import tqdm

try:
    from src.model import ReferenceViT
    from src.dataset import get_cifar10_transforms, CIFAR10_CLASSES
    from src.utils import get_device, set_seed
except ImportError:
    from .model import ReferenceViT
    from .dataset import get_cifar10_transforms, CIFAR10_CLASSES
    from .utils import get_device, set_seed



def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    device: torch.device,
) -> Dict[str, float]:
    """Train the model for a single epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc="Training", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=-1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{correct/total:.3f}"})

    if scheduler is not None:
        scheduler.step()

    return {
        "train_loss": total_loss / total,
        "train_acc": correct / total,
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model accuracy and loss."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, targets in dataloader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, targets)

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=-1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

    return {
        "val_loss": total_loss / total,
        "val_acc": correct / total,
    }


def train_reference_vit(
    config: Dict[str, Any],
    max_train_samples: Optional[int] = None,
    save_dir: str = "checkpoints",
    save_name: str = "reference_vit.pt",
) -> ReferenceViT:
    """
    Train the reference Vision Transformer model.

    Args:
        config: Configuration dictionary.
        max_train_samples: Optional integer to limit training samples for fast execution.
        save_dir: Directory where checkpoints are saved.
        save_name: Checkpoint filename.

    Returns:
        Trained ReferenceViT model.
    """
    seed = config.get("seed", 42)
    set_seed(seed)
    device = get_device()
    print(f"[Train] Using compute device: {device}")

    # Model configuration
    model_cfg = config["model"]
    model = ReferenceViT(
        image_size=model_cfg.get("image_size", 32),
        patch_size=model_cfg.get("patch_size", 4),
        in_channels=model_cfg.get("in_channels", 3),
        embed_dim=model_cfg.get("embed_dim", 192),
        num_blocks=model_cfg.get("num_blocks", 10),
        num_heads=model_cfg.get("num_heads", 3),
        mlp_dim=model_cfg.get("mlp_dim", 768),
        dropout=model_cfg.get("dropout", 0.0),
        attention_dropout=model_cfg.get("attention_dropout", 0.0),
        num_classes=model_cfg.get("num_classes", 10),
    ).to(device)

    train_cfg = config["training"]
    batch_size = train_cfg.get("batch_size", 128)
    epochs = train_cfg.get("epochs", 30)
    lr = float(train_cfg.get("learning_rate", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 0.05))

    # Datasets
    data_dir = config.get("evaluation", {}).get("data_dir", "data")
    raw_data_dir = os.path.join(data_dir, "raw")
    os.makedirs(raw_data_dir, exist_ok=True)

    train_transform = get_cifar10_transforms(train=True)
    val_transform = get_cifar10_transforms(train=False)

    full_train_dataset = torchvision.datasets.CIFAR10(
        root=raw_data_dir, train=True, download=True, transform=train_transform
    )
    val_dataset = torchvision.datasets.CIFAR10(
        root=raw_data_dir, train=False, download=True, transform=val_transform
    )

    if max_train_samples is not None and max_train_samples < len(full_train_dataset):
        print(f"[Train] Subsetting training data to {max_train_samples} samples for rapid execution.")
        train_indices = list(range(max_train_samples))
        train_dataset = Subset(full_train_dataset, train_indices)
    else:
        train_dataset = full_train_dataset

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    os.makedirs(save_dir, exist_ok=True)
    checkpoint_path = os.path.join(save_dir, save_name)

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )

        val_metrics = evaluate_model(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_metrics['train_loss']:.4f} | "
            f"Train Acc: {train_metrics['train_acc']*100:.2f}% | "
            f"Val Loss: {val_metrics['val_loss']:.4f} | "
            f"Val Acc: {val_metrics['val_acc']*100:.2f}%"
        )

        if val_metrics["val_acc"] >= best_val_acc or epoch == 1:
            best_val_acc = val_metrics["val_acc"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_metrics["val_acc"],
                    "config": config,
                },
                checkpoint_path,
            )

    elapsed = time.time() - start_time
    print(f"[Train] Training complete in {elapsed/60:.2f} min. Best Val Acc: {best_val_acc*100:.2f}%")
    print(f"[Train] Checkpoint saved to: {checkpoint_path}")

    # Reload best model weights
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model
