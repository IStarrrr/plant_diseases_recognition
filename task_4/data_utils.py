from pathlib import Path
from typing import Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from config import get_transforms


def get_dataloaders(
    root: Path,
    batch_size: int,
    num_workers: int,
    is_train: bool = True,
    image_size: int = 224,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, list]:
    if not Path(root).exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    train_transform = get_transforms(image_size=image_size, is_train=is_train)
    eval_transform = get_transforms(image_size=image_size, is_train=False)

    full_dataset = ImageFolder(root=str(root))
    targets = np.array(full_dataset.targets)
    indices = np.arange(len(full_dataset))

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.4,
        random_state=seed,
        stratify=targets,
    )
    temp_targets = targets[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.5,
        random_state=seed,
        stratify=temp_targets,
    )

    train_dataset = ImageFolder(root=str(root), transform=train_transform)
    val_dataset = ImageFolder(root=str(root), transform=eval_transform)
    test_dataset = ImageFolder(root=str(root), transform=eval_transform)

    train_subset = Subset(train_dataset, train_idx)
    val_subset = Subset(val_dataset, val_idx)
    test_subset = Subset(test_dataset, test_idx)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    class_names = full_dataset.classes
    return train_loader, val_loader, test_loader, class_names
