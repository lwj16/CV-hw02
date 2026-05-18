import argparse
import json
import random
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import timm
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights, ResNet34_Weights


@dataclass(frozen=True)
class Sample:
    image_path: Path
    label: int
    class_name: str


def parse_bool(value: str) -> bool:
    lowered = value.lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Expected True or False.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune an ImageNet-pretrained ResNet on Oxford-IIIT Pet."
    )
    parser.add_argument("--data-root", type=Path, default=Path("dataset"))
    parser.add_argument(
        "--backbone",
        choices=["resnet18", "resnet34", "vit_tiny"],
        default="resnet18",
        help="Backbone architecture used for transfer learning.",
    )
    parser.add_argument(
        "--pretrained",
        type=parse_bool,
        default=True,
        metavar="{True,False}",
        help="Whether to initialize the backbone with ImageNet pretrained weights.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Training device, e.g. cpu, cuda, cuda:0.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        cuda_build = torch.version.cuda or "not compiled"
        print(
            "Requested CUDA device, but CUDA is unavailable "
            f"(torch CUDA build: {cuda_build}). Falling back to CPU."
        )
        return torch.device("cpu")

    try:
        return torch.device(device_name)
    except RuntimeError as exc:
        raise ValueError(f"Invalid device '{device_name}': {exc}") from exc


def ensure_extracted(data_root: Path) -> None:
    archives = {
        data_root / "images.tar.gz": data_root / "images",
        data_root / "annotations.tar.gz": data_root / "annotations",
    }
    for archive_path, extract_dir in archives.items():
        if extract_dir.exists():
            continue
        if not archive_path.exists():
            raise FileNotFoundError(f"Missing archive: {archive_path}")
        print(f"Extracting {archive_path} -> {data_root}")
        with tarfile.open(archive_path, "r:gz") as archive:
            extract_kwargs = {}
            if "filter" in tarfile.TarFile.extractall.__code__.co_varnames:
                extract_kwargs["filter"] = "data"
            archive.extractall(data_root, **extract_kwargs)


def parse_split(split_path: Path, images_dir: Path) -> list[Sample]:
    samples: list[Sample] = []
    with split_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            image_stem, class_id, *_ = line.split()
            image_path = images_dir / f"{image_stem}.jpg"
            if not image_path.exists():
                raise FileNotFoundError(f"Missing image referenced by split: {image_path}")
            class_name = image_stem.rsplit("_", 1)[0]
            samples.append(Sample(image_path=image_path, label=int(class_id) - 1, class_name=class_name))
    return samples


def stratified_train_val_split(
    samples: list[Sample], val_ratio: float, seed: int
) -> tuple[list[Sample], list[Sample]]:
    by_label: dict[int, list[Sample]] = defaultdict(list)
    for sample in samples:
        by_label[sample.label].append(sample)

    rng = random.Random(seed)
    train_samples: list[Sample] = []
    val_samples: list[Sample] = []

    for class_samples in by_label.values():
        shuffled = class_samples[:]
        rng.shuffle(shuffled)
        val_count = max(1, int(round(len(shuffled) * val_ratio)))
        if val_count >= len(shuffled):
            val_count = len(shuffled) - 1
        val_samples.extend(shuffled[:val_count])
        train_samples.extend(shuffled[val_count:])

    return train_samples, val_samples


class OxfordPetDataset(Dataset):
    def __init__(self, samples: list[Sample], transform: transforms.Compose):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")
        return self.transform(image), sample.label


def build_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(int(image_size * 256 / 224)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, eval_transform


def create_model(
    backbone: str,
    num_classes: int,
    image_size: int = 224,
    pretrained: bool = True,
) -> nn.Module:
    if backbone == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
    elif backbone == "resnet34":
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet34(weights=weights)
    elif backbone == "vit_tiny":
        if image_size % 16 != 0:
            raise ValueError("vit_tiny requires --image-size to be divisible by 16.")
        
        model = timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=pretrained,
            img_size=image_size,
            num_classes=num_classes,
        )
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    if backbone.startswith("resnet"):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        nn.init.normal_(model.fc.weight, mean=0.0, std=0.01)
        nn.init.zeros_(model.fc.bias)
    elif backbone == "vit_tiny":
        nn.init.normal_(model.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(model.head.bias)
    return model


def is_classifier_parameter(backbone: str, parameter_name: str) -> bool:
    if backbone.startswith("resnet"):
        return parameter_name.startswith("fc.")
    if backbone == "vit_tiny":
        return parameter_name.startswith("head.")
    raise ValueError(f"Unsupported backbone: {backbone}")


def create_dataloaders(
    data_root: Path,
    val_ratio: float,
    seed: int,
    image_size: int,
    batch_size: int,
    num_workers: int,
):
    ensure_extracted(data_root)
    images_dir = data_root / "images"
    annotations_dir = data_root / "annotations"

    trainval_samples = parse_split(annotations_dir / "trainval.txt", images_dir)
    test_samples = parse_split(annotations_dir / "test.txt", images_dir)
    train_samples, val_samples = stratified_train_val_split(
        trainval_samples, val_ratio, seed
    )

    train_transform, eval_transform = build_transforms(image_size)
    train_dataset = OxfordPetDataset(train_samples, train_transform)
    val_dataset = OxfordPetDataset(val_samples, eval_transform)
    test_dataset = OxfordPetDataset(test_samples, eval_transform)

    dataloaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }

    class_names = [
        name for _, name in sorted({(sample.label, sample.class_name) for sample in trainval_samples})
    ]
    return dataloaders, class_names


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return (predictions == labels).float().mean().item()


def run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_examples += batch_size

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
    }


def evaluate(model: nn.Module, dataloader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
            total_examples += batch_size

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
    }


def save_checkpoint(
    output_dir: Path,
    model: nn.Module,
    class_names: Iterable[str],
    backbone: str,
    pretrained: bool,
    image_size: int,
    metrics: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": list(class_names),
        "backbone": backbone,
        "pretrained": pretrained,
        "image_size": image_size,
        "metrics": metrics,
    }
    torch.save(checkpoint, output_dir / "best_model.pt")


def train(
    data_root: Path = Path("dataset"),
    backbone: str = "resnet18",
    pretrained: bool = True,
    epochs: int = 10,
    batch_size: int = 32,
    num_workers: int = 2,
    image_size: int = 224,
    head_lr: float = 1e-3,
    backbone_lr: float = 1e-4,
    weight_decay: float = 1e-4,
    val_ratio: float = 0.1,
    seed: int = 42,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_dir: Path = Path("outputs"),
) -> dict:
    data_root = Path(data_root)
    output_dir = Path(output_dir)

    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataloaders, class_names = create_dataloaders(
        data_root=data_root,
        val_ratio=val_ratio,
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    resolved_device = resolve_device(device)
    print(f"Using device: {resolved_device}")
    print(f"Using pretrained weights: {pretrained}")
    model = create_model(
        backbone,
        len(class_names),
        image_size=image_size,
        pretrained=pretrained,
    ).to(resolved_device)
    criterion = nn.CrossEntropyLoss()

    backbone_params = []
    head_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if is_classifier_parameter(backbone, name):
            head_params.append(parameter)
        else:
            backbone_params.append(parameter)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    best_val_accuracy = -1.0
    best_metrics = {}

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, dataloaders["train"], criterion, resolved_device, optimizer)
        val_metrics = evaluate(model, dataloaders["val"], criterion, resolved_device)
        scheduler.step()

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(epoch_metrics)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_metrics['loss']:.4f} acc {train_metrics['accuracy']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} acc {val_metrics['accuracy']:.4f}"
        )

        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            best_metrics = epoch_metrics
            save_checkpoint(
                output_dir,
                model,
                class_names,
                backbone,
                pretrained,
                image_size,
                epoch_metrics,
            )

    checkpoint = torch.load(output_dir / "best_model.pt", map_location=resolved_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, dataloaders["test"], criterion, resolved_device)
    summary = {
        "backbone": backbone,
        "pretrained": pretrained,
        "num_classes": len(class_names),
        "best_val_metrics": best_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(
        f"Test loss {test_metrics['loss']:.4f} | "
        f"Test accuracy {test_metrics['accuracy']:.4f}"
    )
    print(f"Saved checkpoint to {output_dir / 'best_model.pt'}")
    print(f"Saved metrics to {output_dir / 'metrics.json'}")
    return summary


def main() -> None:
    args = parse_args()
    train(
        data_root=args.data_root,
        backbone=args.backbone,
        pretrained=args.pretrained,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        head_lr=args.head_lr,
        backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay,
        val_ratio=args.val_ratio,
        seed=args.seed,
        device=args.device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()