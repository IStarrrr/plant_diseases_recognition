import argparse
import json
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from config import get_config
from data_utils import get_dataloaders
from evaluate import compare_models, evaluate_model, plot_training_history
from models import PlantCNN, get_googlenet, get_resnet50, get_vgg16
from train import train_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(model_name: str, num_classes: int):
    if model_name == "PlantCNN":
        model = PlantCNN(num_classes)
        params = {"head": list(model.parameters())}
        return model, params
    if model_name == "VGG16":
        return get_vgg16(num_classes)
    if model_name == "GoogLeNet":
        return get_googlenet(num_classes)
    if model_name == "ResNet50":
        return get_resnet50(num_classes)
    raise ValueError(f"Unknown model: {model_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plant disease recognition benchmark")
    parser.add_argument("--dataset", default="PDD271", choices=["PDD271", "PlantDoc"])
    parser.add_argument(
        "--model",
        default="all",
        choices=["PlantCNN", "VGG16", "GoogLeNet", "ResNet50", "all"],
    )
    args = parser.parse_args()

    config = get_config(args.dataset)
    results: Dict[str, Dict[str, float]] = {}

    model_names = ["PlantCNN", "VGG16", "GoogLeNet", "ResNet50"]
    if args.model != "all":
        model_names = [args.model]

    for model_name in model_names:
        print(f"\n===== Training {model_name} on {config.dataset_name} =====")
        set_seed(config.seed)

        train_loader, val_loader, test_loader, class_names = get_dataloaders(
            root=config.root,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            is_train=True,
            image_size=config.image_size,
            seed=config.seed,
        )

        model, param_sets = build_model(model_name, config.num_classes)
        config.model_name = model_name

        param_groups = []
        if "finetune" in param_sets:
            param_groups.append({"params": param_sets["finetune"], "lr": config.finetune_lr})
        if "head" in param_sets:
            param_groups.append({"params": param_sets["head"], "lr": config.base_lr})
        config.param_groups = param_groups

        history = train_model(model, train_loader, val_loader, config)
        history_path = config.history_dir / f"{model_name}_history.png"
        plot_training_history(history, history_path)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model.load_state_dict(torch.load(config.model_dir / f"{model_name}_best.pth", map_location=device))

        metrics = evaluate_model(
            model,
            test_loader,
            device,
            class_names,
            save_dir=config.result_dir / model_name,
        )
        results[model_name] = metrics

        summary_path = config.result_dir / "results_summary.txt"
        with summary_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"model": model_name, **metrics}) + "\n")

    compare_models(results, save_dir=config.result_dir)


if __name__ == "__main__":
    main()
