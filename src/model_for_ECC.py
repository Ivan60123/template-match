#!/usr/bin/env python3
"""Use the rune keypoint model to initialize ECC and refine template corners.

The neural network supplies the four template-to-image correspondences
(P0, P1, P2, P3).  Those correspondences are converted into an initial warp
matrix for OpenCV ECC.  ECC then refines the match against the template image,
and the template corner points are transformed with the final warp.

R markers are intentionally ignored: this script only refines T/A fan arms.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODEL_PYTHON_DIR = PROJECT_DIR / "model" / "python"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(MODEL_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_PYTHON_DIR))

import ref  # noqa: E402
from rune_model import DEFAULT_MODEL, RuneModel  # noqa: E402


DEFAULT_MIN_ECC = 0.75
DEFAULT_MAX_OBJECTS = 2
DEFAULT_ROI_MARGIN = 0.12
DEFAULT_ECC_MAX_ITERATIONS = 1000
DEFAULT_ECC_EPSILON = 1e-7
DEFAULT_ECC_GAUSS_SIZE = 5

MOTION_MAP = {
    "translation": cv2.MOTION_TRANSLATION,
    "euclidean": cv2.MOTION_EUCLIDEAN,
    "affine": cv2.MOTION_AFFINE,
    "homography": cv2.MOTION_HOMOGRAPHY,
}


def log(message: str) -> None:
    print(message, flush=True)


@dataclass
class EccResult:
    """One non-R detection and its ECC refinement result."""

    detection: dict[str, Any]
    initial_warp: np.ndarray | None
    initial_corners: np.ndarray | None
    final_warp: np.ndarray | None = None
    corners: np.ndarray | None = None
    ecc_score: float | None = None
    status: str = "review"
    inside_image: bool = False
    overlay_lines: list[list[list[float]]] | None = None
    roi: tuple[int, int, int, int] | None = None
    ecc_attempt: str | None = None

    @property
    def model_name(self) -> str:
        return str(self.detection.get("name", "unknown"))

    @property
    def model_score(self) -> float:
        return float(self.detection.get("score", 0.0))


def prepare_for_ecc(image: np.ndarray, channel: str) -> np.ndarray:
    """Use the same brightness channel and light blur as the existing matcher."""
    gray = ref.brightness_image(image, channel)
    return cv2.GaussianBlur(gray, (3, 3), 0)


def _as_points(points: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    result = np.asarray(points, dtype=np.float32)
    if result.shape != (4, 2):
        raise ValueError(f"P0-P3 must have shape (4, 2), got {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError("P0-P3 contain non-finite coordinates")
    return result


def _affine_from_all_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Least-squares affine estimate using all four correspondences."""
    design = np.concatenate(
        [src, np.ones((src.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    try:
        coefficients, _, rank, _ = np.linalg.lstsq(design, dst, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3:
        return None
    warp = coefficients.T.astype(np.float32)
    if not np.isfinite(warp).all():
        return None
    determinant = float(np.linalg.det(warp[:, :2]))
    if abs(determinant) < 1e-6:
        return None
    return warp


def estimate_initial_warp(
    template_corners: np.ndarray,
    model_keypoints: np.ndarray,
    motion: str,
) -> np.ndarray | None:
    """Estimate a template-pixel -> image-pixel initial warp."""
    src = _as_points(template_corners)
    dst = _as_points(model_keypoints)
    if motion not in MOTION_MAP:
        raise ValueError(f"Unknown ECC motion: {motion}")

    if motion == "translation":
        delta = np.mean(dst - src, axis=0)
        if not np.isfinite(delta).all():
            return None
        return np.array(
            [[1.0, 0.0, float(delta[0])], [0.0, 1.0, float(delta[1])]],
            dtype=np.float32,
        )

    if motion == "euclidean":
        warp, _ = cv2.estimateAffinePartial2D(
            src,
            dst,
            method=cv2.LMEDS,
            refineIters=30,
        )
        if warp is None or not np.isfinite(warp).all():
            return None
        return warp.astype(np.float32)

    if motion == "affine":
        warp = _affine_from_all_points(src, dst)
        if warp is not None:
            return warp
        # A degenerate all-point fit can still be rescued by three points.
        try:
            return cv2.getAffineTransform(src[[0, 1, 3]], dst[[0, 1, 3]]).astype(np.float32)
        except cv2.error:
            return None

    # Homography uses all four correspondences exactly.  P2 can be noisy, so
    # ECC is still responsible for the final geometric refinement.
    try:
        warp = cv2.getPerspectiveTransform(src, dst).astype(np.float32)
    except cv2.error:
        return None
    if not np.isfinite(warp).all() or abs(float(np.linalg.det(warp))) < 1e-8:
        return None
    return warp


def _transform_points(points: np.ndarray, warp: np.ndarray) -> np.ndarray:
    result = ref.transform_points(np.asarray(points, dtype=np.float32), warp)
    if not np.isfinite(result).all():
        raise ValueError("Warp produced non-finite coordinates")
    return result.astype(np.float32)


def _template_boundary(template_shape: Sequence[int]) -> np.ndarray:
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


def make_roi_bounds(
    warp: np.ndarray,
    template_shape: Sequence[int],
    image_shape: Sequence[int],
    model_keypoints: np.ndarray,
    margin_ratio: float,
) -> tuple[int, int, int, int] | None:
    """Return an image-space ROI containing the warped template and network points."""
    image_height, image_width = int(image_shape[0]), int(image_shape[1])
    try:
        template_points = _transform_points(_template_boundary(template_shape), warp)
    except ValueError:
        return None

    points = np.vstack([template_points, np.asarray(model_keypoints, dtype=np.float32)])
    if not np.isfinite(points).all():
        return None

    x0, y0 = np.floor(points.min(axis=0)).astype(int)
    x1, y1 = np.ceil(points.max(axis=0)).astype(int)
    box_width = max(1, x1 - x0)
    box_height = max(1, y1 - y0)
    margin = max(8, int(round(max(box_width, box_height) * float(margin_ratio))))

    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(image_width, x1 + margin)
    y1 = min(image_height, y1 + margin)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return int(x0), int(y0), int(x1), int(y1)


def _offset_warp(warp: np.ndarray, dx: float, dy: float) -> np.ndarray:
    result = warp.copy()
    result[0, 2] += float(dx)
    result[1, 2] += float(dy)
    return result.astype(np.float32)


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
    motion_code = MOTION_MAP[motion]
    warp = np.asarray(initial_warp, dtype=np.float32).copy()
    expected_shape = (3, 3) if motion == "homography" else (2, 3)
    if warp.shape != expected_shape:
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
            motion_code,
            criteria,
            None,
            int(gauss_filter_size),
        )
    except cv2.error:
        return None
    if refined is None or not np.isfinite(refined).all():
        return None
    return float(score), refined.astype(np.float32)


def refine_with_ecc(
    template_gray: np.ndarray,
    image_gray: np.ndarray,
    template_corners: np.ndarray,
    model_keypoints: np.ndarray,
    initial_warp: np.ndarray,
    motion: str,
    max_iterations: int,
    epsilon: float,
    gauss_filter_size: int,
    roi_margin: float,
) -> tuple[np.ndarray | None, np.ndarray | None, float | None, tuple[int, int, int, int] | None, str | None]:
    """Run ECC, trying ROI first and full image as a fallback.

    OpenCV 4.x accepts a template and target with different dimensions for
    affine ECC.  Homography is more prone to non-convergence on a tight ROI,
    so a full-frame retry is used when necessary.
    """
    attempts: list[tuple[str, np.ndarray, float, float, tuple[int, int, int, int] | None]] = []

    if motion != "homography":
        roi = make_roi_bounds(
            initial_warp,
            template_gray.shape,
            image_gray.shape,
            model_keypoints,
            roi_margin,
        )
        if roi is not None:
            x0, y0, x1, y1 = roi
            roi_warp = _offset_warp(initial_warp, -x0, -y0)
            attempts.append(("roi", image_gray[y0:y1, x0:x1], float(x0), float(y0), roi))

    # Full-frame ECC is the stable fallback and is the primary path for
    # homography.  The warp is still template coordinates -> image coordinates.
    attempts.append(("full", image_gray, 0.0, 0.0, None))

    for attempt_name, target, offset_x, offset_y, roi in attempts:
        if target.size == 0:
            continue
        target_warp = _offset_warp(initial_warp, -offset_x, -offset_y)
        result = _run_find_transform_ecc(
            template_gray=template_gray,
            target_gray=target,
            initial_warp=target_warp,
            motion=motion,
            max_iterations=max_iterations,
            epsilon=epsilon,
            gauss_filter_size=gauss_filter_size,
        )
        if result is None:
            continue
        score, refined = result
        full_warp = _offset_warp(refined, offset_x, offset_y)
        corners = _transform_points(template_corners, full_warp)
        return full_warp, corners, score, roi, attempt_name

    return None, None, None, None, None


def _polygon_area(points: np.ndarray) -> float:
    return abs(float(cv2.contourArea(points.reshape(-1, 1, 2))))


def _inside_image(points: np.ndarray, image_shape: Sequence[int]) -> bool:
    height, width = int(image_shape[0]), int(image_shape[1])
    return bool(
        np.all(points[:, 0] >= 0)
        and np.all(points[:, 0] < width)
        and np.all(points[:, 1] >= 0)
        and np.all(points[:, 1] < height)
    )


def _result_to_json(result: EccResult) -> dict[str, Any]:
    detection = result.detection
    payload: dict[str, Any] = {
        "name": result.model_name,
        "class_id": int(detection.get("class_id", -1)),
        "tag_id": int(detection.get("tag_id", -1)),
        "color_id": int(detection.get("color_id", -1)),
        "model_score": result.model_score,
        "model_keypoints": np.asarray(detection.get("keypoints"), dtype=np.float32).round(6).tolist(),
        "status": result.status,
        "inside_image": result.inside_image,
        "ecc_score": result.ecc_score,
        "ecc_attempt": result.ecc_attempt,
        "roi": list(result.roi) if result.roi is not None else None,
        "initial_warp": result.initial_warp.round(8).tolist() if result.initial_warp is not None else None,
        "final_warp": result.final_warp.round(8).tolist() if result.final_warp is not None else None,
        "initial_corners": result.initial_corners.round(4).tolist() if result.initial_corners is not None else None,
        "corners": result.corners.round(4).tolist() if result.corners is not None else None,
    }
    return payload


def process_image(
    image: np.ndarray,
    template_color: np.ndarray,
    template_corners: np.ndarray,
    model: RuneModel,
    channel: str,
    motion: str,
    min_ecc: float,
    button: int,
    max_objects: int,
    min_model_score: float,
    max_iterations: int,
    epsilon: float,
    gauss_filter_size: int,
    roi_margin: float,
) -> tuple[list[EccResult], list[EccResult]]:
    """Return (accepted results, all non-R model detections with review status)."""
    image_gray = prepare_for_ecc(image, channel)
    template_gray = prepare_for_ecc(template_color, channel)
    detections = model.predict(image)

    results: list[EccResult] = []
    for detection in detections:
        if int(detection.get("tag_id", -1)) == 0:
            continue
        if float(detection.get("score", 0.0)) < float(min_model_score):
            continue

        try:
            model_points = _as_points(detection["keypoints"])
        except (KeyError, TypeError, ValueError):
            continue

        initial_warp = estimate_initial_warp(template_corners, model_points, motion)
        if initial_warp is None:
            results.append(
                EccResult(
                    detection=detection,
                    initial_warp=None,
                    initial_corners=None,
                    status="review_initial_failed",
                )
            )
            continue

        try:
            initial_corners = _transform_points(template_corners, initial_warp)
        except ValueError:
            results.append(
                EccResult(
                    detection=detection,
                    initial_warp=initial_warp,
                    initial_corners=None,
                    status="review_initial_failed",
                )
            )
            continue

        final_warp, final_corners, ecc_score, roi, attempt = refine_with_ecc(
            template_gray=template_gray,
            image_gray=image_gray,
            template_corners=template_corners,
            model_keypoints=model_points,
            initial_warp=initial_warp,
            motion=motion,
            max_iterations=max_iterations,
            epsilon=epsilon,
            gauss_filter_size=gauss_filter_size,
            roi_margin=roi_margin,
        )

        result = EccResult(
            detection=detection,
            initial_warp=initial_warp,
            initial_corners=initial_corners,
            final_warp=final_warp,
            corners=final_corners,
            ecc_score=ecc_score,
            roi=roi,
            ecc_attempt=attempt,
        )

        if final_corners is None or final_warp is None or ecc_score is None:
            result.status = "review_ecc_failed"
        else:
            result.inside_image = _inside_image(final_corners, image.shape)
            if _polygon_area(final_corners) < 1.0:
                result.status = "review_invalid_polygon"
            elif int(button) == 1 and ecc_score < float(min_ecc):
                result.status = "review_low_ecc"
            elif not result.inside_image:
                result.status = "review_outside_image"
            else:
                result.status = "accepted"
            result.overlay_lines = ref.template_overlay_lines(
                template_gray,
                final_warp,
                0.0,
                0.0,
            )
        results.append(result)

    accepted = sorted(
        [item for item in results if item.status == "accepted" and item.corners is not None],
        key=lambda item: item.ecc_score if item.ecc_score is not None else -1.0,
        reverse=True,
    )

    kept: list[EccResult] = []
    for item in accepted:
        if any(
            other.corners is not None
            and ref.polygon_iou(item.corners.tolist(), other.corners.tolist()) > 0.35
            for other in kept
        ):
            continue
        kept.append(item)
        if int(max_objects) > 0 and len(kept) >= int(max_objects):
            break
    return kept, results


def _candidate_from_result(result: EccResult) -> ref.Candidate:
    assert result.corners is not None
    corners = result.corners.astype(np.float32)
    x0 = int(math.floor(float(corners[:, 0].min())))
    y0 = int(math.floor(float(corners[:, 1].min())))
    x1 = int(math.ceil(float(corners[:, 0].max())))
    y1 = int(math.ceil(float(corners[:, 1].max())))
    return ref.Candidate(
        x=x0,
        y=y0,
        width=max(1, x1 - x0),
        height=max(1, y1 - y0),
        scale=1.0,
        angle=0.0,
        match_score=result.model_score,
        ecc_score=result.ecc_score,
        corners=corners.round(4).tolist(),
        center=corners.mean(axis=0).round(4).tolist(),
        inside_image=result.inside_image,
        status=result.status,
        overlay_lines=result.overlay_lines or [],
    )


def draw_results(image: np.ndarray, results: Sequence[EccResult]) -> np.ndarray:
    """Keep the existing contour/corner drawing style and add score labels."""
    candidates = [_candidate_from_result(result) for result in results if result.corners is not None]
    output = ref.draw_annotations(image, candidates)
    for result in results:
        if result.corners is None:
            continue
        point = np.rint(result.corners[0]).astype(np.int32)
        label = (
            f"{result.model_name} "
            f"m={result.model_score:.2f} "
            f"ecc={result.ecc_score:.3f}"
            if result.ecc_score is not None
            else result.model_name
        )
        x = int(np.clip(point[0] + 6, 4, max(4, output.shape[1] - 260)))
        y = int(np.clip(point[1] - 10, 16, max(16, output.shape[0] - 4)))
        cv2.putText(
            output,
            label,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return output


def write_report(
    path: Path,
    image_path: Path,
    template_path: Path,
    corners_path: Path,
    model_path: Path,
    args: argparse.Namespace,
    accepted: Sequence[EccResult],
    all_results: Sequence[EccResult],
) -> None:
    report = {
        "source": str(image_path),
        "template": str(template_path),
        "corners_json": str(corners_path),
        "model": str(model_path),
        "channel": args.channel,
        "motion": args.motion,
        "model_policy": args.model_policy,
        "topk": args.topk,
        "min_ecc": args.min_ecc,
        "button": args.button,
        "max_objects": args.max_objects,
        "detected_non_r_count": len(all_results),
        "accepted_count": len(accepted),
        "detections": [_result_to_json(item) for item in all_results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    template_path = ref.resolve_path(args.template, SCRIPT_DIR, "template.png")
    image_path = ref.resolve_path(args.input, SCRIPT_DIR, "input.png")
    corners_path = ref.resolve_path(args.corners_json, SCRIPT_DIR, "corners.json")
    model_path = Path(args.model).expanduser()
    if not model_path.is_absolute():
        model_path = (Path.cwd() / model_path).resolve()
    else:
        model_path = model_path.resolve()

    if not template_path.is_file():
        raise FileNotFoundError(f"找不到模板：{template_path}")
    if not image_path.is_file():
        raise FileNotFoundError(f"找不到输入图片：{image_path}")
    if not corners_path.is_file():
        raise FileNotFoundError(f"找不到角点文件：{corners_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到模型：{model_path}")

    template_color = ref.read_image(template_path)
    image = ref.read_image(image_path)
    template_corners = ref.parse_corners_file(corners_path)

    log(f"[模型] {model_path}")
    log(f"[模板] {template_path}")
    log(f"[角点] {corners_path}")
    log(
        f"[ECC ] motion={args.motion}, min_score={args.min_ecc}, button={args.button}, "
        f"channel={args.channel}, max_objects={args.max_objects}"
    )

    model = RuneModel(
        str(model_path),
        provider=args.provider,
        policy=args.model_policy,
        topk=args.topk,
    )
    accepted, all_results = process_image(
        image=image,
        template_color=template_color,
        template_corners=template_corners,
        model=model,
        channel=args.channel,
        motion=args.motion,
        min_ecc=args.min_ecc,
        button=args.button,
        max_objects=args.max_objects,
        min_model_score=args.min_model_score,
        max_iterations=args.ecc_max_iterations,
        epsilon=args.ecc_epsilon,
        gauss_filter_size=args.ecc_gauss_size,
        roi_margin=args.roi_margin,
    )

    output_dir = Path(args.output_dir).expanduser().resolve() / "model_for_ECC_result"
    output_dir.mkdir(parents=True, exist_ok=True)
    result_image_path = output_dir / f"{image_path.stem}_ecc_result.jpg"
    result_json_path = output_dir / f"{image_path.stem}_ecc_result.json"

    annotated = draw_results(image, accepted)
    ref.write_image(result_image_path, annotated)
    write_report(
        result_json_path,
        image_path,
        template_path,
        corners_path,
        model_path,
        args,
        accepted,
        all_results,
    )

    for item in accepted:
        log(
            f"[目标] {item.model_name} model={item.model_score:.4f} "
            f"ecc={item.ecc_score:.4f} corners={item.corners.round(3).tolist()}"
        )
    for item in all_results:
        if item.status != "accepted":
            log(
                f"[候选] {item.model_name} status={item.status} "
                f"model={item.model_score:.4f} ecc={item.ecc_score}"
            )

    log(f"[输入] {image_path.name}: 检出 {len(all_results)} 个非 R 候选，保留 {len(accepted)} 个")
    log(f"[结果] 图片: {result_image_path}")
    log(f"[结果] JSON: {result_json_path}")
    return result_image_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用神经网络四点初始化 ECC，精修灯臂/扇叶模板角点",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--template", required=True, help="模板图片路径")
    parser.add_argument("--input", required=True, help="输入单张图片路径")
    parser.add_argument("--corners-json", required=True, help="模板四角 JSON 路径")
    parser.add_argument("--output-dir", default=str(PROJECT_DIR / "output"), help="输出根目录")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="ONNX 模型路径")
    parser.add_argument("--provider", default="CPUExecutionProvider", help="ONNX Runtime provider")
    parser.add_argument("--channel", choices=["v", "gray"], default="v", help="ECC 亮度通道")
    parser.add_argument(
        "--motion",
        choices=list(MOTION_MAP),
        default="affine",
        help="ECC 几何变换类型",
    )
    parser.add_argument("--min-ecc", type=float, default=DEFAULT_MIN_ECC, help="ECC 接受阈值")
    parser.add_argument(
        "--button",
        type=int,
        choices=(0, 1),
        default=1,
        help="0 表示取消 ECC 阈值筛选，1 表示使用 min-ecc 阈值筛选",
    )
    parser.add_argument("--max-objects", type=int, default=DEFAULT_MAX_OBJECTS, help="最多保留目标数")
    parser.add_argument(
        "--model-policy",
        choices=["export", "repository"],
        default="export",
        help="模型后处理阈值策略",
    )
    parser.add_argument("--topk", type=int, default=128, help="模型候选排序截断，0 表示全部")
    parser.add_argument("--min-model-score", type=float, default=0.0, help="额外模型分数阈值")
    parser.add_argument("--ecc-max-iterations", type=int, default=DEFAULT_ECC_MAX_ITERATIONS)
    parser.add_argument("--ecc-epsilon", type=float, default=DEFAULT_ECC_EPSILON)
    parser.add_argument("--ecc-gauss-size", type=int, default=DEFAULT_ECC_GAUSS_SIZE)
    parser.add_argument("--roi-margin", type=float, default=DEFAULT_ROI_MARGIN)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result_path = run(args)
        log(f"[完成] 可视化: {result_path}")
        return 0
    except Exception as error:
        log(f"[错误] {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
