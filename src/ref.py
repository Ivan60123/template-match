from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


def log(message: str) -> None:
    print(message, flush=True)


def resolve_path(path_text: str | Path | None, base_dir: Path, default_name: str) -> Path:
    if path_text is None:
        return base_dir / default_name
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def read_image(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError(f"Unable to encode image: {path}")
    encoded.tofile(str(path))


def brightness_image(image: np.ndarray, channel: str) -> np.ndarray:
    if image.ndim == 2:
        return image.copy()
    if image.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D image, got shape {image.shape}")
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if channel == "gray":
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if channel == "v":
        return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2]
    raise ValueError(f"Unknown brightness channel: {channel}")


def parse_corners_file(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Corner file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw: Any = payload
    if isinstance(payload, dict):
        if "corners" in payload:
            raw = payload["corners"]
        elif "points" in payload:
            points = payload["points"]
            if isinstance(points, dict):
                raw = [points.get(f"P{index}") for index in range(4)]
            else:
                raw = points
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != 4
        or any(item is None for item in raw)
    ):
        raise ValueError(f"Corner file does not contain four points: {path}")
    corners = np.asarray(raw, dtype=np.float32)
    if corners.shape != (4, 2):
        raise ValueError(f"Corners must have shape (4, 2), got {corners.shape}")
    if not np.isfinite(corners).all():
        raise ValueError("Corners contain non-finite coordinates")
    return corners


def polygon_area(points: np.ndarray | Sequence[Sequence[float]]) -> float:
    array = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if array.shape[0] < 3:
        return 0.0
    return abs(float(cv2.contourArea(array.reshape(-1, 1, 2))))


def signed_polygon_area(points: np.ndarray | Sequence[Sequence[float]]) -> float:
    array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if array.shape[0] < 3:
        return 0.0
    x_values = array[:, 0]
    y_values = array[:, 1]
    return 0.5 * float(
        np.sum(x_values * np.roll(y_values, -1) - np.roll(x_values, -1) * y_values)
    )


def is_convex_polygon(points: np.ndarray | Sequence[Sequence[float]]) -> bool:
    array = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if array.shape != (4, 2) or not np.isfinite(array).all():
        return False
    if polygon_area(array) < 1e-3:
        return False
    edges = np.roll(array, -1, axis=0) - array
    crosses = np.array(
        [edges[i, 0] * edges[(i + 1) % 4, 1] - edges[i, 1] * edges[(i + 1) % 4, 0]
         for i in range(4)],
        dtype=np.float32,
    )
    return bool(np.all(crosses > 1e-5) or np.all(crosses < -1e-5))


def polygon_iou(
    first: np.ndarray | Sequence[Sequence[float]],
    second: np.ndarray | Sequence[Sequence[float]],
) -> float:
    polygon_a = np.asarray(first, dtype=np.float32).reshape(-1, 1, 2)
    polygon_b = np.asarray(second, dtype=np.float32).reshape(-1, 1, 2)
    area_a = abs(float(cv2.contourArea(polygon_a)))
    area_b = abs(float(cv2.contourArea(polygon_b)))
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(polygon_a, polygon_b)
    union = area_a + area_b - float(intersection)
    return float(intersection) / union if union > 0.0 else 0.0


def polygons_overlap(
    first: np.ndarray | Sequence[Sequence[float]],
    second: np.ndarray | Sequence[Sequence[float]],
) -> bool:
    polygon_a = np.asarray(first, dtype=np.float32).reshape(4, 2)
    polygon_b = np.asarray(second, dtype=np.float32).reshape(4, 2)
    for polygon in (polygon_a, polygon_b):
        for index in range(4):
            edge = polygon[(index + 1) % 4] - polygon[index]
            axis = np.array([-edge[1], edge[0]], dtype=np.float32)
            projection_a = polygon_a @ axis
            projection_b = polygon_b @ axis
            if projection_a.max() < projection_b.min() or projection_b.max() < projection_a.min():
                return False
    return True


def inside_image(points: np.ndarray, image_shape: Sequence[int]) -> bool:
    height, width = int(image_shape[0]), int(image_shape[1])
    array = np.asarray(points, dtype=np.float32)
    return bool(
        np.isfinite(array).all()
        and np.all(array[:, 0] >= 0.0)
        and np.all(array[:, 0] < width)
        and np.all(array[:, 1] >= 0.0)
        and np.all(array[:, 1] < height)
    )


def template_boundary(template_shape: Sequence[int]) -> np.ndarray:
    height, width = int(template_shape[0]), int(template_shape[1])
    return np.array(
        [
            [0.0, 0.0],
            [width - 1.0, 0.0],
            [width - 1.0, height - 1.0],
            [0.0, height - 1.0],
        ],
        dtype=np.float32,
    )


def transform_points(points: np.ndarray, warp: np.ndarray) -> np.ndarray:
    array = np.asarray(points, dtype=np.float32)
    matrix = np.asarray(warp, dtype=np.float32)
    if matrix.shape == (2, 3):
        transformed = cv2.transform(array.reshape(1, -1, 2), matrix)
    elif matrix.shape == (3, 3):
        transformed = cv2.perspectiveTransform(array.reshape(-1, 1, 2), matrix)
    else:
        raise ValueError(f"Unsupported warp shape: {matrix.shape}")
    return transformed.reshape(-1, 2).astype(np.float32)


def clip_line_segment(
    first: np.ndarray | Sequence[float],
    second: np.ndarray | Sequence[float],
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Clip a line segment to the image rectangle using Liang-Barsky."""
    if width <= 0 or height <= 0:
        return None
    x0, y0 = float(first[0]), float(first[1])
    x1, y1 = float(second[0]), float(second[1])
    dx = x1 - x0
    dy = y1 - y0
    x_min, y_min = 0.0, 0.0
    x_max, y_max = float(width - 1), float(height - 1)
    t_enter = 0.0
    t_exit = 1.0

    for p, q in (
        (-dx, x0 - x_min),
        (dx, x_max - x0),
        (-dy, y0 - y_min),
        (dy, y_max - y0),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
            continue
        ratio = q / p
        if p < 0.0:
            if ratio > t_exit:
                return None
            t_enter = max(t_enter, ratio)
        else:
            if ratio < t_enter:
                return None
            t_exit = min(t_exit, ratio)
        if t_enter > t_exit:
            return None

    start = np.array([x0 + t_enter * dx, y0 + t_enter * dy], dtype=np.float64)
    end = np.array([x0 + t_exit * dx, y0 + t_exit * dy], dtype=np.float64)
    start[0] = np.clip(start[0], x_min, x_max)
    start[1] = np.clip(start[1], y_min, y_max)
    end[0] = np.clip(end[0], x_min, x_max)
    end[1] = np.clip(end[1], y_min, y_max)
    return start, end


def template_overlay_lines(
    template_image: np.ndarray,
    warp: np.ndarray,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> list[np.ndarray]:
    if template_image.size == 0:
        return []
    if template_image.ndim == 3:
        gray = cv2.cvtColor(template_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = template_image
    edges = cv2.Canny(gray, 30, 100)
    edges = cv2.dilate(edges, np.ones((2, 2), dtype=np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    min_area = max(2.0, gray.shape[0] * gray.shape[1] * 0.0002)
    lines: list[np.ndarray] = []
    for contour in contours:
        if abs(float(cv2.contourArea(contour))) < min_area:
            continue
        points = contour.reshape(-1, 2).astype(np.float32)
        if points.shape[0] < 3:
            continue
        transformed = transform_points(points, warp)
        if not np.isfinite(transformed).all():
            continue
        transformed[:, 0] += float(offset_x)
        transformed[:, 1] += float(offset_y)
        lines.append(transformed)
    return lines


def shift_warp(warp: np.ndarray, dx: float, dy: float) -> np.ndarray:
    matrix = np.asarray(warp, dtype=np.float32)
    if matrix.shape == (2, 3):
        shifted = matrix.copy()
        shifted[0, 2] += float(dx)
        shifted[1, 2] += float(dy)
        return shifted
    if matrix.shape == (3, 3):
        translation = np.eye(3, dtype=np.float32)
        translation[0, 2] = float(dx)
        translation[1, 2] = float(dy)
        return (translation @ matrix).astype(np.float32)
    raise ValueError(f"Unsupported warp shape: {matrix.shape}")


def warp_determinant(warp: np.ndarray) -> float:
    matrix = np.asarray(warp, dtype=np.float64)
    if matrix.shape not in ((2, 3), (3, 3)):
        return 0.0
    return float(np.linalg.det(matrix[:2, :2]))


def warp_is_finite(warp: np.ndarray) -> bool:
    matrix = np.asarray(warp, dtype=np.float32)
    return bool(
        matrix.shape in ((2, 3), (3, 3))
        and np.isfinite(matrix).all()
        and abs(warp_determinant(matrix)) > 1e-6
    )


def bounding_box(points: np.ndarray, image_shape: Sequence[int]) -> tuple[int, int, int, int] | None:
    height, width = int(image_shape[0]), int(image_shape[1])
    array = np.asarray(points, dtype=np.float32)
    if array.size == 0 or not np.isfinite(array).all():
        return None
    x0 = max(0, int(math.floor(float(array[:, 0].min()))))
    y0 = max(0, int(math.floor(float(array[:, 1].min()))))
    x1 = min(width, int(math.ceil(float(array[:, 0].max()))))
    y1 = min(height, int(math.ceil(float(array[:, 1].max()))))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def round_points(points: np.ndarray | None, digits: int = 4) -> list[list[float]] | None:
    if points is None:
        return None
    return np.asarray(points, dtype=np.float32).round(digits).tolist()


def round_matrix(matrix: np.ndarray | None, digits: int = 8) -> list[list[float]] | None:
    if matrix is None:
        return None
    return np.asarray(matrix, dtype=np.float32).round(digits).tolist()
