from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR.parent / "data_set"

# Update these paths if your dataset lives elsewhere.
PDD271_ROOT = DATA_ROOT / "PDD271" / "Sample"
PLANTDOC_ROOT = DATA_ROOT / "PlantDoc-Dataset-master" / "train"


@dataclass
class Config:
    dataset_name: str
    root: Path
    num_classes: int
    batch_size: int = 32
    num_workers: int = 4
    image_size: int = 224
    epochs: int = 30
    base_lr: float = 1e-4
    finetune_lr: float = 1e-5
    weight_decay: float = 1e-4
    seed: int = 42
    aux_weight: float = 0.3
    output_root: Path = field(default_factory=lambda: BASE_DIR / "results")
    model_dir: Path = field(init=False)
    log_dir: Path = field(init=False)
    result_dir: Path = field(init=False)
    history_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.model_dir = self.output_root / "models" / self.dataset_name
        self.log_dir = self.output_root / "logs" / self.dataset_name
        self.result_dir = self.output_root / "metrics" / self.dataset_name
        self.history_dir = self.output_root / "history" / self.dataset_name
        for path in [self.output_root, self.model_dir, self.log_dir, self.result_dir, self.history_dir]:
            path.mkdir(parents=True, exist_ok=True)


DATASET_CONFIGS: Dict[str, Config] = {
    "PDD271": Config(dataset_name="PDD271", root=PDD271_ROOT, num_classes=271),
    "PlantDoc": Config(dataset_name="PlantDoc", root=PLANTDOC_ROOT, num_classes=27),
}


def get_config(dataset_name: str) -> Config:
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Use 'PDD271' or 'PlantDoc'.")
    return DATASET_CONFIGS[dataset_name]


def get_transforms(image_size: int, is_train: bool) -> transforms.Compose:
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
