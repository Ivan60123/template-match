#!/usr/bin/env python3
"""Use the armor keypoint model to initialize ECC and refine template corners."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ref  # noqa: E402
from template_match import ArmorTemplate, ArmorTemplateLibrary, TemplateKey  # noqa: E402


DEFAULT_MODEL = PROJECT_DIR / "model" / "models" / "yolov10n-kpts-latest.onnx"
DEFAULT_TEMPLATE_DIR = PROJECT_DIR / "template&corner"
DEFAULT_PROVIDER = "CPUExecutionProvider"
DEFAULT_TOP_K = 128
DEFAULT_COLORS_NUM = 4
DEFAULT_TAGS_NUM = 9
DEFAULT_CHANNEL = "v"
DEFAULT_MOTION = "affine"
DEFAULT_MIN_ECC = 0.5
DEFAULT_BUTTON = 1
DEFAULT_MIN_COLOR_SCORE = 0.3
DEFAULT_MIN_TAG_SCORE = 0.5
DEFAULT_MIN_MODEL_SCORE = 0.0
DEFAULT_ROI_MARGIN = 0.2
DEFAULT_MAX_CORNER_SHIFT_RATIO = 0.5
DEFAULT_ECC_MAX_ITERATIONS = 500
DEFAULT_ECC_EPSILON = 1e-6
DEFAULT_ECC_GAUSS_SIZE = 5

MOTION_MAP = {
    "translation": cv2.MOTION_TRANSLATION,
    "euclidean": cv2.MOTION_EUCLIDEAN,
    "affine": cv2.MOTION_AFFINE,
    "homography": cv2.MOTION_HOMOGRAPHY,
}


def log(message: str) -> None:
    print(message, flush=True)


@dataclass(frozen=True)
class ArmorConfig:
    channel: str = DEFAULT_CHANNEL
    motion: str = DEFAULT_MOTION
    min_ecc: float = DEFAULT_MIN_ECC
    button: int = DEFAULT_BUTTON
    min_color_score: float = DEFAULT_MIN_COLOR_SCORE
    min_tag_score: float = DEFAULT_MIN_TAG_SCORE
    min_model_score: float = DEFAULT_MIN_MODEL_SCORE
    roi_margin: float = DEFAULT_ROI_MARGIN
    max_corner_shift_ratio: float = DEFAULT_MAX_CORNER_SHIFT_RATIO
    max_iterations: int = DEFAULT_ECC_MAX_ITERATIONS
    epsilon: float = DEFAULT_ECC_EPSILON
    gauss_filter_size: int = DEFAULT_ECC_GAUSS_SIZE
    template_index_mode: str = "armor"
    colors_num: int = DEFAULT_COLORS_NUM
    tags_num: int = DEFAULT_TAGS_NUM
    topk: int = DEFAULT_TOP_K
    nms: bool = True
    provider: str = DEFAULT_PROVIDER

    def __post_init__(self) -> None:
        if self.channel not in ("v", "gray"):
            raise ValueError(f"Unknown channel: {self.channel}")
        if self.template_index_mode not in ("armor", "class_id", "tag"):
            raise ValueError(f"Unknown template index mode: {self.template_index_mode}")
        if self.motion not in MOTION_MAP:
            raise ValueError(f"Unknown ECC motion: {self.motion}")
        if self.button not in (0, 1):
            raise ValueError("button must be 0 or 1")
        if self.colors_num <= 0 or self.tags_num <= 0:
            raise ValueError("colors_num and tags_num must be positive")
        if self.max_iterations <= 0 or self.epsilon <= 0.0:
            raise ValueError("ECC iteration count and epsilon must be positive")
        if self.gauss_filter_size < 1 or self.gauss_filter_size % 2 == 0:
            raise ValueError("gauss_filter_size must be a positive odd number")


@dataclass
class ModelDetection:
    raw_index: int
    color_id: int
    tag_id: int
    class_id: int
    color_score: float
    tag_score: float
    score: float
    keypoints: np.ndarray


@dataclass
class EccResult:
    detection: ModelDetection
    template_index: TemplateKey | None = None
    template_image: np.ndarray | None = None
    template_image_path: Path | None = None
    template_corners_path: Path | None = None
    initial_warp: np.ndarray | None = None
    final_warp: np.ndarray | None = None
    ecc_corners: np.ndarray | None = None
    corners: np.ndarray | None = None
    ecc_score: float | None = None
    ecc_attempt: str | None = None
    roi: tuple[int, int, int, int] | None = None
    status: str = "review"
    accepted: bool = False
    inside_image: bool = False
    geometry_source: str = "none"
    message: str | None = None


def _as_points(points: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    result = np.asarray(points, dtype=np.float32)
    if result.shape != (4, 2):
        raise ValueError(f"P0-P3 must have shape (4, 2), got {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError("P0-P3 contain non-finite coordinates")
    return result


def _affine_from_all_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    design = np.concatenate([src, np.ones((src.shape[0], 1), dtype=np.float32)], axis=1)
    try:
        coefficients, _, rank, _ = np.linalg.lstsq(design, dst, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3:
        return None
    warp = coefficients.T.astype(np.float32)
    return warp if ref.warp_is_finite(warp) else None


def _same_winding(src: np.ndarray, dst: np.ndarray) -> bool:
    src_area = ref.signed_polygon_area(src)
    dst_area = ref.signed_polygon_area(dst)
    return bool(abs(src_area) > 1e-6 and abs(dst_area) > 1e-6 and src_area * dst_area > 0.0)


def estimate_initial_warp(
    template_corners: np.ndarray,
    model_keypoints: np.ndarray,
    motion: str,
) -> np.ndarray | None:
    src = _as_points(template_corners)
    dst = _as_points(model_keypoints)
    if motion not in MOTION_MAP:
        raise ValueError(f"Unknown ECC motion: {motion}")
    if not _same_winding(src, dst):
        return None

    if motion == "translation":
        delta = np.mean(dst - src, axis=0)
        warp = np.array(
            [[1.0, 0.0, float(delta[0])], [0.0, 1.0, float(delta[1])]],
            dtype=np.float32,
        )
        return warp if ref.warp_is_finite(warp) else None

    if motion == "euclidean":
        try:
            warp, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS, refineIters=30)
            if warp is None:
                warp, _ = cv2.estimateAffinePartial2D(src, dst, method=0)
        except cv2.error:
            warp = None
        if warp is None or not ref.warp_is_finite(warp):
            return None
        mapped = ref.transform_points(src, warp)
        return warp.astype(np.float32) if _same_winding(dst, mapped) else None

    if motion == "affine":
        warp = _affine_from_all_points(src, dst)
        if warp is None:
            try:
                warp = cv2.getAffineTransform(src[[0, 1, 3]], dst[[0, 1, 3]]).astype(np.float32)
            except cv2.error:
                return None
        if warp is None or not ref.warp_is_finite(warp):
            return None
        mapped = ref.transform_points(src, warp)
        return warp.astype(np.float32) if _same_winding(dst, mapped) else None

    try:
        warp = cv2.getPerspectiveTransform(src, dst).astype(np.float32)
    except cv2.error:
        return None
    if warp is None or not ref.warp_is_finite(warp):
        return None
    mapped = ref.transform_points(src, warp)
    return warp if _same_winding(dst, mapped) else None


def _run_find_transform_ecc(
    template_gray: np.ndarray,
    target_gray: np.ndarray,
    initial_warp: np.ndarray,
    motion: str,
    max_iterations: int,
    epsilon: float,
    gauss_filter_size: int,
) -> tuple[float, np.ndarray] | None:
    if motion not in MOTION_MAP:
        raise ValueError(f"Unknown ECC motion: {motion}")
    warp = np.asarray(initial_warp, dtype=np.float32).copy()
    expected_shape = (3, 3) if motion == "homography" else (2, 3)
    if warp.shape != expected_shape or not np.isfinite(warp).all():
        return None

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        int(max_iterations),
        float(epsilon),
    )
    try:
        score, refined = cv2.findTransformECC(
            template_gray,
            target_gray,
            warp,
            MOTION_MAP[motion],
            criteria,
            None,
            int(gauss_filter_size),
        )
    except cv2.error:
        return None
    if refined is None or not ref.warp_is_finite(refined):
        return None
    return float(score), refined.astype(np.float32)


def make_roi_bounds(
    warp: np.ndarray,
    template_shape: Sequence[int],
    image_shape: Sequence[int],
    model_keypoints: np.ndarray,
    margin_ratio: float,
) -> tuple[int, int, int, int] | None:
    boundary = ref.transform_points(ref.template_boundary(template_shape), warp)
    if not np.isfinite(boundary).all():
        return None
    points = np.vstack([boundary, np.asarray(model_keypoints, dtype=np.float32)])
    bounds = ref.bounding_box(points, image_shape)
    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds
    box_width = max(1, x1 - x0)
    box_height = max(1, y1 - y0)
    margin = max(8, int(round(max(box_width, box_height) * float(margin_ratio))))
    image_height, image_width = int(image_shape[0]), int(image_shape[1])
    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(image_width, x1 + margin)
    y1 = min(image_height, y1 + margin)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return int(x0), int(y0), int(x1), int(y1)


def refine_with_ecc(
    template_gray: np.ndarray,
    image_gray: np.ndarray,
    template_corners: np.ndarray,
    model_keypoints: np.ndarray,
    initial_warp: np.ndarray,
    config: ArmorConfig,
) -> tuple[np.ndarray | None, np.ndarray | None, float | None, tuple[int, int, int, int] | None, str | None]:
    margin_ratios = (
        ("roi", float(config.roi_margin)),
        ("roi_wide", max(float(config.roi_margin) * 2.0 + 0.1, 0.3)),
    )
    seen_rois: set[tuple[int, int, int, int]] = set()
    attempts: list[tuple[str, tuple[int, int, int, int]]] = []
    for name, margin_ratio in margin_ratios:
        roi = make_roi_bounds(
            initial_warp,
            template_gray.shape,
            image_gray.shape,
            model_keypoints,
            margin_ratio,
        )
        if roi is not None and roi not in seen_rois:
            seen_rois.add(roi)
            attempts.append((name, roi))

    for attempt_name, roi in attempts:
        x0, y0, x1, y1 = roi
        target = image_gray[y0:y1, x0:x1]
        if target.size == 0:
            continue
        roi_warp = ref.shift_warp(initial_warp, -x0, -y0)
        result = _run_find_transform_ecc(
            template_gray=template_gray,
            target_gray=target,
            initial_warp=roi_warp,
            motion=config.motion,
            max_iterations=config.max_iterations,
            epsilon=config.epsilon,
            gauss_filter_size=config.gauss_filter_size,
        )
        if result is None:
            continue
        score, refined_roi_warp = result
        full_warp = ref.shift_warp(refined_roi_warp, x0, y0)
        if not ref.warp_is_finite(full_warp):
            continue
        corners = ref.transform_points(template_corners, full_warp)
        if not np.isfinite(corners).all():
            continue
        return full_warp, corners, score, roi, attempt_name
    return None, None, None, None, None


def _corner_shift_ratio(initial: np.ndarray, final: np.ndarray) -> float:
    diagonal_a = float(np.linalg.norm(initial[0] - initial[2]))
    diagonal_b = float(np.linalg.norm(initial[1] - initial[3]))
    reference = max(1.0, 0.5 * (diagonal_a + diagonal_b))
    max_shift = float(np.linalg.norm(final - initial, axis=1).max())
    return max_shift / reference


def _prepare_brightness(image: np.ndarray, channel: str) -> np.ndarray:
    return cv2.GaussianBlur(ref.brightness_image(image, channel), (3, 3), 0)


class ArmorModel:
    def __init__(self, model_path: Path, config: ArmorConfig) -> None:
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError(
                "onnxruntime is required to run the armor detector model"
            ) from error

        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        available = ort.get_available_providers()
        if config.provider not in available:
            raise RuntimeError(
                f"Provider {config.provider} is unavailable; available providers: {available}"
            )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=options, providers=[config.provider]
        )
        self.config = config
        self.input_name = self.session.get_inputs()[0].name
        input_node = self.session.get_inputs()[0]
        output_node = self.session.get_outputs()[0]
        self.output_name = output_node.name
        self.dtype = np.float32 if "float" in input_node.type else np.uint8
        self.input_shape = list(input_node.shape)
        self.layout, self.input_height, self.input_width, self.input_channels = (
            self._parse_input_layout(self.input_shape)
        )
        self.feature_count = 2 * 4 + config.colors_num + config.tags_num
        declared_features = output_node.shape[-1] if output_node.shape else None
        if isinstance(declared_features, int) and declared_features != self.feature_count:
            raise ValueError(
                f"Model output has {declared_features} features, expected "
                f"{self.feature_count} for colors_num={config.colors_num}, "
                f"tags_num={config.tags_num}"
            )

    @staticmethod
    def _parse_input_layout(shape: Sequence[object]) -> tuple[str, int, int, int]:
        if len(shape) != 4:
            raise ValueError(f"Expected a 4D model input, got shape {shape}")
        if isinstance(shape[-1], int) and shape[-1] in (3, 4):
            height = shape[1] if isinstance(shape[1], int) else 384
            width = shape[2] if isinstance(shape[2], int) else 640
            return "NHWC", int(height), int(width), int(shape[-1])
        if isinstance(shape[1], int) and shape[1] in (3, 4):
            height = shape[2] if isinstance(shape[2], int) else 384
            width = shape[3] if isinstance(shape[3], int) else 640
            return "NCHW", int(height), int(width), int(shape[1])
        raise ValueError(f"Cannot determine model input layout from shape {shape}")

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected a BGR image, got shape {image.shape}")

        resized = cv2.resize(
            image, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR
        )
        if self.input_channels == 4:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2BGRA)

        array = resized.astype(self.dtype, copy=False)
        if self.layout == "NCHW":
            array = np.transpose(array, (2, 0, 1))
        return np.ascontiguousarray(array[None])

    def predict(self, image: np.ndarray) -> list[ModelDetection]:
        tensor = self._preprocess(image)
        raw = self.session.run([self.output_name], {self.input_name: tensor})[0]
        predictions = np.asarray(raw, dtype=np.float32)
        if predictions.ndim == 3 and predictions.shape[0] == 1:
            predictions = predictions[0]
        if predictions.ndim != 2 or predictions.shape[1] != self.feature_count:
            raise ValueError(
                f"Unexpected model output shape {predictions.shape}; "
                f"expected (N, {self.feature_count})"
            )

        points_channels = 2 * 4
        color_start = points_channels
        tag_start = color_start + self.config.colors_num
        if self.config.topk > 0 and predictions.shape[0] > self.config.topk:
            colors = predictions[:, color_start:tag_start]
            tags = predictions[:, tag_start:self.feature_count]
            ranking = colors.max(axis=1) * tags.max(axis=1)
            ranking = np.where(np.isfinite(ranking), ranking, -np.inf)
            order = np.argsort(-ranking, kind="stable")[: self.config.topk]
        else:
            order = np.arange(predictions.shape[0], dtype=np.int64)

        original_height, original_width = image.shape[:2]
        scale_x = float(original_width) / float(self.input_width)
        scale_y = float(original_height) / float(self.input_height)
        detections: list[ModelDetection] = []

        for raw_index in order:
            row = predictions[int(raw_index)]
            if not np.isfinite(row).all():
                continue
            color_values = row[color_start:tag_start]
            tag_values = row[tag_start:self.feature_count]
            color_id = int(np.argmax(color_values))
            tag_id = int(np.argmax(tag_values))
            color_score = float(color_values[color_id])
            tag_score = float(tag_values[tag_id])
            score = color_score * tag_score
            if color_score < float(self.config.min_color_score):
                continue
            if tag_score < float(self.config.min_tag_score):
                continue
            if score < float(self.config.min_model_score):
                continue

            keypoints = row[:points_channels].reshape(4, 2).copy()
            keypoints[:, 0] *= scale_x
            keypoints[:, 1] *= scale_y
            if not np.isfinite(keypoints).all() or ref.polygon_area(keypoints) < 1e-4:
                continue

            detections.append(
                ModelDetection(
                    raw_index=int(raw_index),
                    color_id=color_id,
                    tag_id=tag_id,
                    class_id=color_id * self.config.tags_num + tag_id,
                    color_score=color_score,
                    tag_score=tag_score,
                    score=float(score),
                    keypoints=keypoints.astype(np.float32),
                )
            )

        detections.sort(key=lambda item: (-item.score, item.raw_index))
        if self.config.nms:
            kept: list[ModelDetection] = []
            for detection in detections:
                if not ref.is_convex_polygon(detection.keypoints):
                    kept.append(detection)
                    continue
                if any(
                    ref.is_convex_polygon(other.keypoints)
                    and ref.polygons_overlap(detection.keypoints, other.keypoints)
                    for other in kept
                ):
                    continue
                kept.append(detection)
            detections = kept
        return detections


def _refine_one_template(
    image: np.ndarray,
    image_gray: np.ndarray,
    detection: ModelDetection,
    initial_points: np.ndarray,
    template_key: TemplateKey,
    templates: ArmorTemplateLibrary,
    config: ArmorConfig,
) -> EccResult:
    result = EccResult(
        detection=detection,
        template_index=template_key,
        corners=initial_points.copy(),
        geometry_source="nn_initial",
        inside_image=ref.inside_image(initial_points, image.shape),
    )

    try:
        template: ArmorTemplate = templates.get(template_key)
    except (FileNotFoundError, ValueError) as error:
        result.status = "review_template_missing"
        result.geometry_source = "nn_fallback"
        result.message = str(error)
        return result

    result.template_image_path = template.image_path
    result.template_corners_path = template.corners_path
    result.template_image = template.image
    initial_warp = estimate_initial_warp(template.corners, initial_points, config.motion)
    if initial_warp is None:
        result.status = "review_initial_failed"
        result.geometry_source = "nn_fallback"
        return result
    result.initial_warp = initial_warp

    final_warp, ecc_corners, ecc_score, roi, attempt = refine_with_ecc(
        template_gray=template.brightness,
        image_gray=image_gray,
        template_corners=template.corners,
        model_keypoints=initial_points,
        initial_warp=initial_warp,
        config=config,
    )
    result.final_warp = final_warp
    result.ecc_corners = ecc_corners
    result.ecc_score = ecc_score
    result.roi = roi
    result.ecc_attempt = attempt

    if final_warp is None or ecc_corners is None or ecc_score is None:
        result.status = "review_ecc_failed"
        result.geometry_source = "nn_fallback"
        return result

    if not ref.is_convex_polygon(ecc_corners) or not _same_winding(initial_points, ecc_corners):
        result.status = "review_invalid_polygon"
        result.geometry_source = "nn_fallback"
        return result

    shift_ratio = _corner_shift_ratio(initial_points, ecc_corners)
    if (
        config.max_corner_shift_ratio > 0.0
        and shift_ratio > float(config.max_corner_shift_ratio)
    ):
        result.status = "review_large_shift"
        result.geometry_source = "nn_fallback"
        result.message = (
            f"ECC corner shift ratio {shift_ratio:.4f} exceeds "
            f"{config.max_corner_shift_ratio:.4f}"
        )
        return result

    result.corners = ecc_corners.astype(np.float32).copy()
    result.geometry_source = "ecc"
    result.inside_image = ref.inside_image(result.corners, image.shape)
    if config.button == 1 and float(ecc_score) < float(config.min_ecc):
        result.status = "review_low_ecc"
    else:
        result.status = "accepted"
        result.accepted = True
    return result


def _candidate_rank(result: EccResult) -> tuple[int, float]:
    priority = {
        "accepted": 0,
        "review_low_ecc": 1,
        "review_invalid_polygon": 2,
        "review_large_shift": 3,
        "review_ecc_failed": 4,
        "review_initial_failed": 5,
        "review_template_missing": 6,
        "review_invalid_initial_polygon": 7,
    }
    score = result.ecc_score if result.ecc_score is not None else float("-inf")
    return priority.get(result.status, 99), -float(score)


def process_image(
    image: np.ndarray,
    model: ArmorModel,
    templates: ArmorTemplateLibrary,
    config: ArmorConfig,
) -> list[EccResult]:
    if image is None or image.size == 0:
        raise ValueError("Input image is empty")
    image_gray = _prepare_brightness(image, config.channel)
    detections = model.predict(image)
    results: list[EccResult] = []

    for detection in detections:
        initial_points = detection.keypoints.astype(np.float32).copy()
        candidate_indexes = templates.candidate_indexes(detection.color_id, detection.tag_id)
        if not ref.is_convex_polygon(initial_points):
            results.append(
                EccResult(
                    detection=detection,
                    template_index=candidate_indexes[0] if candidate_indexes else None,
                    corners=initial_points.copy(),
                    status="review_invalid_initial_polygon",
                    geometry_source="nn_fallback",
                    inside_image=ref.inside_image(initial_points, image.shape),
                )
            )
            continue

        attempts = [
            _refine_one_template(
                image=image,
                image_gray=image_gray,
                detection=detection,
                initial_points=initial_points,
                template_key=template_key,
                templates=templates,
                config=config,
            )
            for template_key in candidate_indexes
        ]
        if not attempts:
            continue
        results.append(min(attempts, key=_candidate_rank))

    return results


def result_to_json(result: EccResult) -> dict[str, object]:
    detection = result.detection
    return {
        "name": f"{detection.color_id}_{detection.tag_id}",
        "raw_index": detection.raw_index,
        "class_id": detection.class_id,
        "color_id": detection.color_id,
        "tag_id": detection.tag_id,
        "model_score": detection.score,
        "color_score": detection.color_score,
        "tag_score": detection.tag_score,
        "template_index": result.template_index,
        "template_image": str(result.template_image_path) if result.template_image_path else None,
        "template_corners": str(result.template_corners_path) if result.template_corners_path else None,
        "model_keypoints": ref.round_points(detection.keypoints, 4),
        "initial_warp": ref.round_matrix(result.initial_warp, 8),
        "final_warp": ref.round_matrix(result.final_warp, 8),
        "ecc_score": result.ecc_score,
        "ecc_attempt": result.ecc_attempt,
        "roi": list(result.roi) if result.roi is not None else None,
        "ecc_corners": ref.round_points(result.ecc_corners, 4),
        "corners": ref.round_points(result.corners, 4),
        "geometry_source": result.geometry_source,
        "inside_image": result.inside_image,
        "status": result.status,
        "accepted": result.accepted,
        "message": result.message,
    }


def draw_results(image: np.ndarray, results: Sequence[EccResult]) -> np.ndarray:
    output = image.copy()
    height, width = output.shape[:2]
    for result in results:
        if (
            not result.accepted
            or result.final_warp is None
            or result.template_image is None
        ):
            continue
        for line in ref.template_overlay_lines(result.template_image, result.final_warp):
            contour = np.asarray(line, dtype=np.float64).reshape(-1, 2)
            if contour.shape[0] < 2:
                continue
            for index in range(contour.shape[0]):
                clipped = ref.clip_line_segment(
                    contour[index],
                    contour[(index + 1) % contour.shape[0]],
                    width,
                    height,
                )
                if clipped is None:
                    continue
                start, end = clipped
                start_point = (
                    int(np.clip(np.rint(start[0]), 0, width - 1)),
                    int(np.clip(np.rint(start[1]), 0, height - 1)),
                )
                end_point = (
                    int(np.clip(np.rint(end[0]), 0, width - 1)),
                    int(np.clip(np.rint(end[1]), 0, height - 1)),
                )
                cv2.line(output, start_point, end_point, (0, 255, 0), 1, cv2.LINE_AA)
    return output


def build_report(
    source_path: Path,
    model_path: Path,
    template_dir: Path,
    image: np.ndarray,
    config: ArmorConfig,
    results: Sequence[EccResult],
) -> dict[str, object]:
    accepted_count = sum(1 for item in results if item.accepted)
    return {
        "source": str(source_path),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "model": str(model_path),
        "template_dir": str(template_dir),
        "config": asdict(config),
        "detected_count": len(results),
        "accepted_count": accepted_count,
        "detections": [result_to_json(item) for item in results],
    }


def write_outputs(
    source_path: Path,
    output_dir: Path,
    model_path: Path,
    template_dir: Path,
    image: np.ndarray,
    config: ArmorConfig,
    results: Sequence[EccResult],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = source_path.stem or "image"
    image_path = output_dir / f"{stem}_ecc_result.png"
    report_path = output_dir / f"{stem}_ecc_result.json"
    ref.write_image(image_path, draw_results(image, results))
    report = build_report(source_path, model_path, template_dir, image, config, results)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return image_path, report_path


def add_processing_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Armor keypoint ONNX model")
    parser.add_argument(
        "--template-dir",
        default=str(DEFAULT_TEMPLATE_DIR),
        help="Directory containing real armor templates such as 3.png/3.json and B3.png/B3.json",
    )
    parser.add_argument(
        "--template-index-mode",
        choices=("armor", "class_id", "tag"),
        default="armor",
        help="armor: real template names; class_id/tag: legacy numeric template names",
    )
    parser.add_argument("--channel", choices=("v", "gray"), default=DEFAULT_CHANNEL)
    parser.add_argument("--motion", choices=tuple(MOTION_MAP), default=DEFAULT_MOTION)
    parser.add_argument("--min-ecc", type=float, default=DEFAULT_MIN_ECC)
    parser.add_argument(
        "--button",
        type=int,
        choices=(0, 1),
        default=DEFAULT_BUTTON,
        help="0 disables the ECC score filter; 1 applies min-ecc",
    )
    parser.add_argument("--min-color-score", type=float, default=DEFAULT_MIN_COLOR_SCORE)
    parser.add_argument("--min-tag-score", type=float, default=DEFAULT_MIN_TAG_SCORE)
    parser.add_argument("--min-model-score", type=float, default=DEFAULT_MIN_MODEL_SCORE)
    parser.add_argument("--topk", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--nms",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Suppress overlapping model proposals with the repository SAT rule",
    )
    parser.add_argument("--colors-num", type=int, default=DEFAULT_COLORS_NUM)
    parser.add_argument("--tags-num", type=int, default=DEFAULT_TAGS_NUM)
    parser.add_argument("--roi-margin", type=float, default=DEFAULT_ROI_MARGIN)
    parser.add_argument(
        "--max-corner-shift-ratio",
        type=float,
        default=DEFAULT_MAX_CORNER_SHIFT_RATIO,
        help="Reject ECC results whose largest corner move exceeds this fraction of the diagonal; 0 disables",
    )
    parser.add_argument("--ecc-max-iterations", type=int, default=DEFAULT_ECC_MAX_ITERATIONS)
    parser.add_argument("--ecc-epsilon", type=float, default=DEFAULT_ECC_EPSILON)
    parser.add_argument("--ecc-gauss-size", type=int, default=DEFAULT_ECC_GAUSS_SIZE)
    parser.add_argument("--provider", default=DEFAULT_PROVIDER)


def config_from_args(args: argparse.Namespace) -> ArmorConfig:
    return ArmorConfig(
        channel=args.channel,
        motion=args.motion,
        min_ecc=args.min_ecc,
        button=args.button,
        min_color_score=args.min_color_score,
        min_tag_score=args.min_tag_score,
        min_model_score=args.min_model_score,
        roi_margin=args.roi_margin,
        max_corner_shift_ratio=args.max_corner_shift_ratio,
        max_iterations=args.ecc_max_iterations,
        epsilon=args.ecc_epsilon,
        gauss_filter_size=args.ecc_gauss_size,
        template_index_mode=args.template_index_mode,
        colors_num=args.colors_num,
        tags_num=args.tags_num,
        topk=args.topk,
        nms=args.nms,
        provider=args.provider,
    )


def run(args: argparse.Namespace) -> tuple[Path, Path]:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {input_path}")
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    template_dir = Path(args.template_dir).expanduser().resolve()
    if not template_dir.is_dir():
        raise FileNotFoundError(f"Template directory not found: {template_dir}")
    output_dir = Path(args.output_dir).expanduser().resolve()

    config = config_from_args(args)
    image = ref.read_image(input_path)
    model = ArmorModel(model_path, config)
    templates = ArmorTemplateLibrary(
        template_dir=template_dir,
        channel=config.channel,
        tags_num=config.tags_num,
        index_mode=config.template_index_mode,
    )
    results = process_image(image, model, templates, config)
    image_path, report_path = write_outputs(
        source_path=input_path,
        output_dir=output_dir,
        model_path=model_path,
        template_dir=template_dir,
        image=image,
        config=config,
        results=results,
    )
    log(
        f"[done] {input_path.name}: {len(results)} candidates, "
        f"{sum(1 for item in results if item.accepted)} accepted"
    )
    log(f"[image] {image_path}")
    log(f"[json ] {report_path}")
    return image_path, report_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Use armor neural-network keypoints to initialize ECC corner refinement",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="Input image path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    add_processing_arguments(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
        return 0
    except Exception as error:  # noqa: BLE001
        log(f"[error] {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
