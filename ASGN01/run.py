import argparse
import csv
import itertools
from dataclasses import dataclass
from pathlib import Path

from train import train


@dataclass(frozen=True)
class Experiment:
    name: str
    backbone: str
    pretrained: bool
    epochs: int
    head_lr: float
    backbone_lr: float


def parse_bool(value: str) -> bool:
    lowered = value.lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Expected True or False.")


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run a hyperparameter sweep for train.py and write a CSV summary."
    )
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument("--data-root", type=Path, default=Path("dataset"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs") / "hparam_sweep")
    parser.add_argument(
        "--summary-name",
        default="results.csv",
        help="CSV filename written under --output-root.",
    )
    parser.add_argument(
        "--backbone",
        choices=["resnet18", "resnet34", "vit_tiny"],
        nargs="+",
        default=["resnet34"],
        help="One or more backbone architectures to include in the experiment grid.",
    )
    parser.add_argument(
        "--pretrained",
        type=parse_bool,
        nargs="+",
        default=[True],
        metavar="{True,False}",
        help="One or more pretrained settings to include in the experiment grid.",
    )
    parser.add_argument(
        "--epochs-grid",
        type=int,
        nargs="+",
        default=[10, 12],
        help="Epoch values to evaluate.",
    )
    parser.add_argument(
        "--head-lr-grid",
        type=float,
        nargs="+",
        default=[5e-4, 1e-3, 2e-3],
        help="Classifier-head learning rates to evaluate.",
    )
    parser.add_argument(
        "--backbone-lr-grid",
        type=float,
        nargs="+",
        default=[5e-5, 1e-4],
        help="Backbone learning rates to evaluate.",
    )
    parser.add_argument(
        "--search-mode",
        choices=["grid", "paired"],
        default="grid",
        help="Use a full Cartesian product or pair head/backbone LR lists by position.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="Limit how many experiments to execute after the sweep is built.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="How many top experiments to show in the console summary.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run experiments even if metrics.json already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without executing train.py.",
    )
    args = parser.parse_args()
    args.project_root = args.project_root.resolve()
    args.data_root = resolve_path(args.project_root, args.data_root)
    args.output_root = resolve_path(args.project_root, args.output_root)
    return args


def resolve_path(project_root: Path, value: Path) -> Path:
    if value.is_absolute():
        return value.resolve()
    return (project_root / value).resolve()


def format_float(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def supports_pretrained(backbone: str) -> bool:
    return backbone in {"resnet18", "resnet34", "vit_tiny"}


def build_experiments(args: argparse.Namespace) -> list[Experiment]:
    if args.search_mode == "grid":
        combinations = itertools.product(
            args.backbone,
            args.pretrained,
            args.epochs_grid,
            args.head_lr_grid,
            args.backbone_lr_grid,
        )
    else:
        if len(args.head_lr_grid) != len(args.backbone_lr_grid):
            raise ValueError(
                "paired mode requires --head-lr-grid and --backbone-lr-grid to have the same length"
            )
        combinations = (
            (backbone, pretrained, epochs, head_lr, backbone_lr)
            for backbone in args.backbone
            for pretrained in args.pretrained
            for epochs in args.epochs_grid
            for head_lr, backbone_lr in zip(args.head_lr_grid, args.backbone_lr_grid)
        )

    experiments = []
    seen = set()
    for backbone, pretrained, epochs, head_lr, backbone_lr in combinations:
        if pretrained and not supports_pretrained(backbone):
            continue
        key = (backbone, pretrained, epochs, head_lr, backbone_lr)
        if key in seen:
            continue
        seen.add(key)
        mode_tag = "pretrained" if pretrained else "scratch"
        experiments.append(
            Experiment(
                name=(
                    f"{backbone}_{mode_tag}_e{epochs}_head{format_float(head_lr)}"
                    f"_backbone{format_float(backbone_lr)}"
                ),
                backbone=backbone,
                pretrained=pretrained,
                epochs=epochs,
                head_lr=head_lr,
                backbone_lr=backbone_lr,
            )
        )

    experiments.sort(
        key=lambda item: (item.backbone, item.pretrained, item.epochs, item.head_lr, item.backbone_lr)
    )
    if args.max_runs is not None:
        experiments = experiments[: args.max_runs]
    return experiments


def collect_result(
    experiment: Experiment,
    output_dir: Path,
    status: str,
    summary: dict | None = None,
    error: str | None = None,
) -> dict:
    result = {
        "name": experiment.name,
        "output_dir": str(output_dir),
        "status": status,
        "error": error,
        "backbone": experiment.backbone,
        "pretrained": experiment.pretrained,
        "epochs": experiment.epochs,
        "head_lr": experiment.head_lr,
        "backbone_lr": experiment.backbone_lr,
        "num_classes": None,
        "best_epoch": None,
        "best_val_accuracy": None,
        "best_val_loss": None,
        "test_accuracy": None,
        "test_loss": None,
    }

    if summary is None:
        return result

    best_val_metrics = summary.get("best_val_metrics", {})
    test_metrics = summary.get("test_metrics", {})
    result.update(
        {
            "backbone": summary.get("backbone", experiment.backbone),
            "pretrained": summary.get("pretrained", experiment.pretrained),
            "num_classes": summary.get("num_classes"),
            "best_epoch": best_val_metrics.get("epoch"),
            "best_val_accuracy": best_val_metrics.get("val_accuracy"),
            "best_val_loss": best_val_metrics.get("val_loss"),
            "test_accuracy": test_metrics.get("accuracy"),
            "test_loss": test_metrics.get("loss"),
        }
    )
    return result


def run_experiment(args: argparse.Namespace, experiment: Experiment) -> dict:
    output_dir = args.output_root / experiment.name
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists() and not args.force:
        print(f"[skip] {experiment.name} -> existing metrics found")
        return collect_result(
            experiment,
            output_dir,
            status="skipped",
            summary=read_summary(metrics_path),
        )

    if args.dry_run:
        print(
            "[dry-run] "
            f"{experiment.name} | epochs={experiment.epochs} | "
            f"head_lr={experiment.head_lr} | backbone_lr={experiment.backbone_lr}"
        )
        return collect_result(experiment, output_dir, status="dry-run")

    print(f"[run] {experiment.name}")
    try:
        summary = train(
            data_root=args.data_root,
            backbone=experiment.backbone,
            pretrained=experiment.pretrained,
            epochs=experiment.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            image_size=args.image_size,
            head_lr=experiment.head_lr,
            backbone_lr=experiment.backbone_lr,
            weight_decay=args.weight_decay,
            val_ratio=args.val_ratio,
            seed=args.seed,
            device=args.device,
            output_dir=output_dir,
        )
    except Exception as exc:
        return collect_result(
            experiment,
            output_dir,
            status="failed",
            error=str(exc),
        )

    return collect_result(
        experiment,
        output_dir,
        status="completed",
        summary=summary,
    )


def read_summary(metrics_path: Path) -> dict:
    import json

    with metrics_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "name",
        "status",
        "error",
        "pretrained",
        "backbone",
        "epochs",
        "head_lr",
        "backbone_lr",
        "num_classes",
        "best_epoch",
        "best_val_accuracy",
        "best_val_loss",
        "test_accuracy",
        "test_loss",
        "output_dir",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def main() -> int:
    args = parse_args()
    experiments = build_experiments(args)
    if not experiments:
        raise ValueError("No experiments were generated. Check the search arguments.")

    args.output_root.mkdir(parents=True, exist_ok=True)
    print(f"Planned experiments: {len(experiments)}")
    results = [run_experiment(args, experiment) for experiment in experiments]

    results.sort(
        key=lambda item: (
            item["best_val_accuracy"] is not None,
            item["best_val_accuracy"] or -1.0,
            item["test_accuracy"] or -1.0,
        ),
        reverse=True,
    )
    csv_path = args.output_root / args.summary_name
    write_csv(csv_path, results)

    completed_results = [
        item for item in results if item["status"] in {"completed", "skipped"} and item["best_val_accuracy"] is not None
    ]
    if completed_results:
        best_run = completed_results[0]
        print(
            "Best run: "
            f"{best_run['name']} | val_acc={best_run['best_val_accuracy']:.4f} | "
            f"test_acc={best_run['test_accuracy']:.4f}"
        )

    leaderboard = completed_results[: args.top_k]
    if leaderboard:
        print("Top results:")
        for index, item in enumerate(leaderboard, start=1):
            print(
                f"  {index}. {item['name']} | epochs={item['epochs']} | "
                f"head_lr={item['head_lr']} | backbone_lr={item['backbone_lr']} | "
                f"val_acc={item['best_val_accuracy']:.4f} | test_acc={item['test_accuracy']:.4f}"
            )
    else:
        print("No completed runs with metrics yet.")

    print(f"Saved CSV summary to {csv_path}")

    return 1 if any(item["status"] == "failed" for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())