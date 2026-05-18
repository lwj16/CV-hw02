from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from asgn02_utils import (
    CLASS_NAMES,
    center_from_box,
    color_for_track,
    draw_box_label,
    point_side,
    resolve_line_points,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run video detection + multi-object tracking and count line crossings."
    )
    parser.add_argument("--model", type=Path, required=True, help="Path to trained YOLO weights.")
    parser.add_argument("--source", type=Path, default=Path("test.mp4"), help="Input video path.")
    parser.add_argument(
        "--output-video",
        type=Path,
        default=Path("outputs/test_tracked.mp4"),
        help="Annotated video path.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/test_tracks.csv"),
        help="Frame-by-frame tracking log.",
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=Path("outputs/test_tracking_summary.json"),
        help="Tracking and line-count summary.",
    )
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument(
        "--line-points",
        type=int,
        nargs=4,
        default=None,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Absolute pixel coordinates for the counting line.",
    )
    parser.add_argument(
        "--line-ratios",
        type=float,
        nargs=4,
        default=(0.5, 0.05, 0.5, 0.95),
        metavar=("X1R", "Y1R", "X2R", "Y2R"),
        help="Relative coordinates in [0, 1] used when --line-points is omitted. Defaults to a vertical line at the image center.",
    )
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def read_video_meta(source: Path) -> tuple[float, int, int]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Unable to read video shape from: {source}")
    return fps, width, height


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model weights not found: {args.model}")
    if not args.source.exists():
        raise FileNotFoundError(f"Video source not found: {args.source}")

    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)

    fps, width, height = read_video_meta(args.source)
    line = resolve_line_points(width, height, tuple(args.line_points) if args.line_points else None, tuple(args.line_ratios))

    writer = cv2.VideoWriter(
        str(args.output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open output video writer: {args.output_video}")

    model = YOLO(str(args.model))
    line_state: dict[int, float] = {}
    counted_ids: set[int] = set()
    class_tally: dict[str, int] = {}
    tracked_ids: set[int] = set()
    frame_count = 0

    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "frame_idx",
            "track_id",
            "class_id",
            "class_name",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "center_x",
            "center_y",
            "line_side",
            "counted",
        ]
        writer_csv = csv.DictWriter(handle, fieldnames=fieldnames)
        writer_csv.writeheader()

        results = model.track(
            source=str(args.source),
            stream=True,
            persist=True,
            tracker=args.tracker,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            verbose=False,
        )

        for frame_idx, result in enumerate(results):
            frame = result.orig_img.copy()
            cv2.line(frame, line[0], line[1], (0, 255, 255), 3)

            boxes = result.boxes
            ids = boxes.id.int().tolist() if boxes.id is not None else []
            xyxy_list = boxes.xyxy.tolist() if boxes.xyxy is not None else []
            cls_list = boxes.cls.int().tolist() if boxes.cls is not None else []
            conf_list = boxes.conf.tolist() if boxes.conf is not None else []

            for box, class_id, confidence, track_id in zip(xyxy_list, cls_list, conf_list, ids):
                track_id = int(track_id)
                tracked_ids.add(track_id)
                class_name = CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else str(class_id)
                center = center_from_box(box)
                side = point_side(center, line)
                previous_side = line_state.get(track_id)
                counted = False
                if previous_side is not None and side * previous_side < 0 and track_id not in counted_ids:
                    counted_ids.add(track_id)
                    class_tally[class_name] = class_tally.get(class_name, 0) + 1
                    counted = True
                if abs(side) > 1.0:
                    line_state[track_id] = side

                label = f"ID {track_id} {class_name} {confidence:.2f}"
                draw_box_label(frame, box, label, color_for_track(track_id))
                writer_csv.writerow(
                    {
                        "frame_idx": frame_idx,
                        "track_id": track_id,
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": f"{confidence:.5f}",
                        "x1": f"{box[0]:.2f}",
                        "y1": f"{box[1]:.2f}",
                        "x2": f"{box[2]:.2f}",
                        "y2": f"{box[3]:.2f}",
                        "center_x": f"{center[0]:.2f}",
                        "center_y": f"{center[1]:.2f}",
                        "line_side": f"{side:.4f}",
                        "counted": int(counted),
                    }
                )

            cv2.rectangle(frame, (12, 12), (350, 92), (20, 20, 20), -1)
            cv2.putText(
                frame,
                f"Crossing Count: {len(counted_ids)}",
                (24, 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Active Tracks: {len(ids)}",
                (24, 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (200, 255, 200),
                2,
                lineType=cv2.LINE_AA,
            )
            writer.write(frame)
            frame_count = frame_idx + 1

    writer.release()

    summary = {
        "source": str(args.source.resolve()),
        "model": str(args.model.resolve()),
        "output_video": str(args.output_video.resolve()),
        "output_csv": str(args.output_csv.resolve()),
        "frame_count": frame_count,
        "fps": fps,
        "resolution": [width, height],
        "tracker": args.tracker,
        "counting_line": {
            "x1": line[0][0],
            "y1": line[0][1],
            "x2": line[1][0],
            "y2": line[1][1],
        },
        "unique_tracked_ids": len(tracked_ids),
        "crossing_total": len(counted_ids),
        "crossing_by_class": class_tally,
    }
    args.output_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
