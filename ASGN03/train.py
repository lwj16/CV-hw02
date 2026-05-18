from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import OxfordPetSegmentationDataset
from losses import build_loss
from metrics import batch_intersection_union, compute_mean_iou, pixel_accuracy
from model import UNet


@dataclass
class EpochMetrics:
    loss: float
    miou: float
    pixel_acc: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a scratch U-Net on Oxford-IIIT Pet segmentation.")
    parser.add_argument("--data-root", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", choices=["ce", "dice", "combo"], default="ce")
    parser.add_argument("--compare-all", action="store_true")
    parser.add_argument("--save-every", type=int, default=5)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str | None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    train_dataset = OxfordPetSegmentationDataset(
        root=args.data_root,
        split="trainval",
        image_size=args.image_size,
        augment=True,
    )
    val_dataset = OxfordPetSegmentationDataset(
        root=args.data_root,
        split="test",
        image_size=args.image_size,
        augment=False,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Adam | None,
    num_classes: int,
) -> EpochMetrics:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_acc = 0.0
    intersections = torch.zeros(num_classes, device=device)
    unions = torch.zeros(num_classes, device=device)

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, masks in tqdm(loader, leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, masks)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            total_acc += pixel_accuracy(logits, masks) * images.size(0)
            batch_intersections, batch_unions = batch_intersection_union(logits, masks, num_classes)
            intersections += batch_intersections
            unions += batch_unions

    dataset_size = len(loader.dataset)
    return EpochMetrics(
        loss=total_loss / dataset_size,
        miou=compute_mean_iou(intersections, unions),
        pixel_acc=total_acc / dataset_size,
    )


def train_single_configuration(args: argparse.Namespace, loss_name: str, device: torch.device) -> dict:
    num_classes = 3
    train_loader, val_loader = create_loaders(args)
    model = UNet(in_channels=3, num_classes=num_classes, base_channels=args.base_channels).to(device)
    criterion = build_loss(loss_name, num_classes=num_classes).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)

    run_dir = args.output_dir / loss_name
    run_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best_val_miou = -1.0
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, num_classes)
        val_metrics = run_epoch(model, val_loader, criterion, device, None, num_classes)
        elapsed = time.time() - start_time

        epoch_record = {
            "epoch": epoch,
            "train": asdict(train_metrics),
            "val": asdict(val_metrics),
            "seconds": elapsed,
        }
        history.append(epoch_record)
        print(
            f"[{loss_name}] epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_metrics.loss:.4f} train_mIoU={train_metrics.miou:.4f} "
            f"val_loss={val_metrics.loss:.4f} val_mIoU={val_metrics.miou:.4f} "
            f"val_acc={val_metrics.pixel_acc:.4f} time={elapsed:.1f}s"
        )

        if val_metrics.miou > best_val_miou:
            best_val_miou = val_metrics.miou
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "args": vars(args),
                    "loss": loss_name,
                    "best_val_miou": best_val_miou,
                },
                run_dir / "best_model.pt",
            )

        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(model.state_dict(), run_dir / f"checkpoint_epoch_{epoch}.pt")

    metrics = {
        "loss": loss_name,
        "best_epoch": best_epoch,
        "best_val_miou": best_val_miou,
        "history": history,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    loss_names = ["ce", "dice", "combo"] if args.compare_all else [args.loss]
    comparison: list[dict] = []
    for loss_name in loss_names:
        metrics = train_single_configuration(args, loss_name, device)
        comparison.append(
            {
                "loss": metrics["loss"],
                "best_epoch": metrics["best_epoch"],
                "best_val_miou": metrics["best_val_miou"],
            }
        )

    comparison.sort(key=lambda item: item["best_val_miou"], reverse=True)
    summary = {
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "base_channels": args.base_channels,
        "results": comparison,
    }
    summary_path = args.output_dir / "comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()