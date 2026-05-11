from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm


def _unpack_outputs(outputs: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    if isinstance(outputs, tuple):
        main = outputs[0]
        aux = list(outputs[1:])
        return main, aux
    return outputs, []


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    aux_weight: float = 0.3,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_correct = 0
    total = 0

    progress = tqdm(loader, desc="train", leave=False)
    for images, labels in progress:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        main_out, aux_outs = _unpack_outputs(outputs)

        loss = criterion(main_out, labels)
        for aux in aux_outs:
            loss = loss + aux_weight * criterion(aux, labels)

        loss.backward()
        optimizer.step()

        _, preds = torch.max(main_out, 1)
        running_loss += loss.item() * images.size(0)
        running_correct += torch.sum(preds == labels).item()
        total += images.size(0)

        progress.set_postfix(loss=loss.item())

    avg_loss = running_loss / max(total, 1)
    avg_acc = running_correct / max(total, 1)
    return avg_loss, avg_acc


def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int]]:
    model.eval()
    running_loss = 0.0
    running_correct = 0
    total = 0
    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="val", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            main_out, _ = _unpack_outputs(outputs)
            loss = criterion(main_out, labels)

            _, preds = torch.max(main_out, 1)
            running_loss += loss.item() * images.size(0)
            running_correct += torch.sum(preds == labels).item()
            total += images.size(0)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = running_loss / max(total, 1)
    avg_acc = running_correct / max(total, 1)
    return avg_loss, avg_acc, all_preds, all_labels


def train_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    config,
) -> Dict[str, List[float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    if getattr(config, "param_groups", None):
        optimizer = torch.optim.Adam(config.param_groups, weight_decay=config.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=config.base_lr, weight_decay=config.weight_decay)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )

    best_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            aux_weight=config.aux_weight,
        )
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:02d}/{config.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = model.state_dict()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= 10:
            print("Early stopping triggered.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model_save_path = config.model_dir / f"{config.model_name}_best.pth"
    torch.save(model.state_dict(), model_save_path)

    return history
