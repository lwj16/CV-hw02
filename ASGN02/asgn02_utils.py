from __future__ import annotations

from math import sqrt
from typing import Iterable

import cv2


CLASS_NAMES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]


def color_for_track(track_id: int) -> tuple[int, int, int]:
    base = max(track_id, 0) + 1
    return (
        (37 * base) % 255,
        (17 * base + 80) % 255,
        (29 * base + 160) % 255,
    )


def draw_box_label(
    frame,
    box: Iterable[float],
    label: str,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    (text_width, text_height), baseline = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        2,
    )
    top = max(0, y1 - text_height - baseline - 6)
    cv2.rectangle(frame, (x1, top), (x1 + text_width + 8, y1), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 4, y1 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        lineType=cv2.LINE_AA,
    )


def resolve_line_points(
    width: int,
    height: int,
    line_points: tuple[int, int, int, int] | None,
    line_ratios: tuple[float, float, float, float],
) -> tuple[tuple[int, int], tuple[int, int]]:
    if line_points is not None:
        return (line_points[0], line_points[1]), (line_points[2], line_points[3])

    x1 = int(round(line_ratios[0] * width))
    y1 = int(round(line_ratios[1] * height))
    x2 = int(round(line_ratios[2] * width))
    y2 = int(round(line_ratios[3] * height))
    return (x1, y1), (x2, y2)


def point_side(point: tuple[float, float], line: tuple[tuple[int, int], tuple[int, int]]) -> float:
    (x1, y1), (x2, y2) = line
    px, py = point
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


def center_from_box(box: Iterable[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def box_iou(box_a: Iterable[float], box_b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def center_distance(box_a: Iterable[float], box_b: Iterable[float]) -> float:
    ax, ay = center_from_box(box_a)
    bx, by = center_from_box(box_b)
    return sqrt((ax - bx) ** 2 + (ay - by) ** 2)
