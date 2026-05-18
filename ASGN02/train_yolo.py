from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a YOLO model on the prepared VisDrone dataset.")
    parser.add_argument("--data", type=Path, default=Path("data/visdrone_yolo/data.yaml"))
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--project", type=Path, default=Path("runs/detect"))
    parser.add_argument("--name", type=str, default="visdrone_yolov8n")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def resolve_device(device: str | None) -> str:
    if device:
        return device
    return "0" if torch.cuda.is_available() else "cpu"


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(
            f"Dataset yaml not found at {args.data}. Run prepare_visdrone.py first."
        )

    device = resolve_device(args.device)
    project_dir = args.project.resolve()
    model = YOLO(args.model)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        project=str(project_dir),
        name=args.name,
        patience=args.patience,
        cache=args.cache,
        resume=args.resume,
        exist_ok=True,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    summary = {
        "data": str(args.data.resolve()),
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "device": device,
        "save_dir": str(save_dir.resolve()),
        "best_weights": str((save_dir / "weights" / "best.pt").resolve()),
        "last_weights": str((save_dir / "weights" / "last.pt").resolve()),
    }
    (save_dir / "train_args.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
