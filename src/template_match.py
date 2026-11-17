from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ref  # noqa: E402

DEFAULT_COARSE_SCALES = ",".join(f"{0.10 + 0.02 * i:.2f}" for i in range(41))
DEFAULT_COARSE_ANGLES = ",".join(str(angle) for angle in range(0, 360, 5))
LOCAL_CANDIDATES_PER_SOURCE = 3


def log(message: str) -> None:
    print(message, flush=True)

#图像预处理：转换颜色通道，轻微模糊
def prepare_for_match(image: np.ndarray, channel: str = "v") -> np.ndarray:

    gray = ref.brightness_image(image, channel)

    return cv2.GaussianBlur(gray, (3, 3), 0)


def is_nearly_identical(a: ref.Candidate, b: ref.Candidate) -> bool:
    """判断两个局部候选是否只是同一位置/尺度/角度的近似重复。"""
    return (
        abs(a.x - b.x) < 2
        and abs(a.y - b.y) < 2
        and abs(a.scale - b.scale) < 0.005
        and abs(a.angle - b.angle) < 1.0
    )


def select_local_candidates(
    candidates: Sequence[ref.Candidate],
    limit: int = LOCAL_CANDIDATES_PER_SOURCE,
) -> list[ref.Candidate]:
    """按匹配分数保留最多 limit 个近似不重复的局部候选。"""
    ordered = sorted(candidates, key=lambda item: item.match_score, reverse=True)
    selected: list[ref.Candidate] = []
    for candidate in ordered:
        if any(is_nearly_identical(candidate, item) for item in selected):
            continue
        selected.append(candidate)
        if len(selected) >= limit:
            break
    return selected


def refine_candidates_local(
    image_gray: np.ndarray,
    template_gray: np.ndarray,
    source_candidates: Sequence[ref.Candidate],
    scale_step: float,
    angle_step: float,
    scale_radius: float,
    angle_radius: float,
    match_threshold: float,
    max_candidates: int,
) -> list[ref.Candidate]:
    """在当前候选附近做局部多尺度、多角度精搜。"""
    source_candidates = sorted(
        source_candidates,
        key=lambda item: item.match_score,
        reverse=True,
    )
    if max_candidates > 0:
        source_candidates = source_candidates[:max_candidates]

    candidates: list[ref.Candidate] = []

    for coarse in source_candidates:
        margin = max(10, int(round(max(coarse.width, coarse.height) * 0.1)))
        x0 = max(0, coarse.x - margin)
        y0 = max(0, coarse.y - margin)
        x1 = min(image_gray.shape[1], coarse.x + coarse.width + margin)
        y1 = min(image_gray.shape[0], coarse.y + coarse.height + margin)
        roi = image_gray[y0:y1, x0:x1]
        if roi.size == 0:
            continue

        scale_start = max(0.05, coarse.scale - scale_radius)
        scale_end = coarse.scale + scale_radius
        local_scales = np.arange(scale_start, scale_end + 1e-9, scale_step).tolist()
        angle_start = coarse.angle - angle_radius
        angle_end = coarse.angle + angle_radius
        local_angles = np.arange(angle_start, angle_end + 1e-9, angle_step).tolist()
        local_candidates = ref.find_match_candidates(
            image_gray=roi,
            template_gray=template_gray,
            scales=local_scales,
            angles=local_angles,
            match_threshold=match_threshold,
            max_per_scale=3,
        )
        if not local_candidates:
            continue
        for candidate in select_local_candidates(local_candidates):
            candidate.x += x0
            candidate.y += y0
            candidates.append(candidate)

    return candidates


def match_image(
    image: np.ndarray,
    template: np.ndarray,
    scales: Sequence[float],    #第一次搜索的尺度
    angles: Sequence[float],    #第一次搜索的角度
    fine_scale_step: float,     #第二次搜索的步长
    fine_angle_step: float,
    fine_scale_radius: float,   #半径
    fine_angle_radius: float,
    ultra_scale_step: float,
    ultra_angle_step: float,
    ultra_scale_radius: float,
    ultra_angle_radius: float,
    max_coarse_candidates: int,     #每轮最多保存多少个
    match_threshold: float,         #第一轮全局匹配的最低分数
    fine_match_threshold: float,
    ultra_match_threshold: float,
    post_match_threshold: float,
    min_ecc: float,
    template_corners: np.ndarray,
    max_objects: int=2,       #最多保留两个最终结果
    channel: str = "v",
    motion: str = "affine",   #ECC 几何变换类型
) -> list[ref.Candidate]:
    image_gray = prepare_for_match(image, channel)
    template_gray = prepare_for_match(template, channel)

    # 第一轮：粗尺度角度，快速找候选。
    coarse_candidates = ref.find_match_candidates(
        image_gray=image_gray,
        template_gray=template_gray,
        scales=scales,
        angles=angles,
        match_threshold=match_threshold,
        max_per_scale=5,
    )
    coarse_candidates = ref.nms_candidates(coarse_candidates, threshold=0.35)

    # 第二轮：1% 尺度、2° 角度局部搜索。
    medium_candidates = refine_candidates_local(
        image_gray=image_gray,
        template_gray=template_gray,
        source_candidates=coarse_candidates,
        scale_step=fine_scale_step,
        angle_step=fine_angle_step,
        scale_radius=fine_scale_radius,
        angle_radius=fine_angle_radius,
        match_threshold=fine_match_threshold,
        max_candidates=max_coarse_candidates,
    )

    # 第三轮：0.1% 尺度、0.1° 角度局部搜索。
    fine_candidates = refine_candidates_local(
        image_gray=image_gray,
        template_gray=template_gray,
        source_candidates=medium_candidates,
        scale_step=ultra_scale_step,
        angle_step=ultra_angle_step,
        scale_radius=ultra_scale_radius,
        angle_radius=ultra_angle_radius,
        match_threshold=ultra_match_threshold,
        max_candidates=max_coarse_candidates,
    )

    ranked_candidates = sorted(
        fine_candidates,
        key=lambda item: item.match_score,
        reverse=True,
    )
    match_passed = [
        item for item in ranked_candidates
        if item.match_score >= post_match_threshold
    ]

    refined: list[ref.Candidate] = []
    for candidate in match_passed:
        refined.append(
            ref.refine_candidate(
                image_gray=image_gray,
                template_gray=template_gray,
                template_corners=template_corners,
                candidate=candidate,
                motion_type=motion,
                max_iterations=1000,
                epsilon=1e-7,
                gauss_filter_size=5,
                min_ecc_score=min_ecc,
            )
        )

    ecc_accepted = sorted(
        [
            item for item in refined
            if item.status == "accepted"
            and item.ecc_score is not None
            and item.ecc_score >= min_ecc
        ],
        key=lambda item: item.ecc_score,
        reverse=True,
    )

    kept: list[ref.Candidate] = []
    for candidate in ecc_accepted:
        if candidate.corners is None:
            continue
        if any(
            kept_item.corners is not None
            and ref.polygon_iou(candidate.corners, kept_item.corners) > 0.35
            for kept_item in kept
        ):
            continue
        kept.append(candidate)
        if len(kept) >= max_objects:
            break
    return kept


def load_template_corners(args: argparse.Namespace) -> np.ndarray:
    """加载手动提供的模板四角点。"""
    corners_path = ref.resolve_path(args.corners_json, SCRIPT_DIR, "corners.json")
    log(f"[模板] 使用手动角点文件：{corners_path}")
    return ref.parse_corners_file(corners_path)


def real_image_test(
    args: argparse.Namespace,
    template_color: np.ndarray,
) -> Path:
    image_path = Path(args.input).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"找不到输入图片：{image_path}")

    template_corners = load_template_corners(args)
    image = ref.read_image(image_path)
    objects = match_image(
        image,
        template_color,
        ref.parse_scales(args.scales),
        ref.parse_angles(args.angles),
        args.fine_scale_step,
        args.fine_angle_step,
        args.fine_scale_radius,
        args.fine_angle_radius,
        args.ultra_scale_step,
        args.ultra_angle_step,
        args.ultra_scale_radius,
        args.ultra_angle_radius,
        args.max_coarse_candidates,
        args.match_threshold,
        args.fine_match_threshold,
        args.ultra_match_threshold,
        args.post_match_threshold,
        args.min_ecc,
        max_objects=args.max_objects,
        channel=args.channel,
        motion=args.motion,
        template_corners=template_corners,
    )

    output_dir = Path(args.output_dir).expanduser().resolve() / "prepared_template_result"
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"{image_path.stem}_marker_result.jpg"
    annotated = ref.draw_annotations(image, objects)
    ref.write_image(result_path, annotated)

    log(
        f"[ECC ] motion={args.motion}, min_score={args.min_ecc}, "
        f"post_match={args.post_match_threshold}"
    )
    log(f"[输入] {image_path.name}: 检出 {len(objects)} 个候选")
    log(f"       可视化: {result_path}")
    return result_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用已有模板进行能量机关可激活标识匹配与 ECC 精配准",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--template", required=True, help="模板图片")
    parser.add_argument("--input", required=True, help="输入图片")
    parser.add_argument("--output-dir", default=str(SCRIPT_DIR / "output"),help="输出路径")
    parser.add_argument("--channel", choices=["v", "gray"], default="v")
    parser.add_argument(
        "--motion",
        choices=["translation", "euclidean", "affine", "homography"],
        default="affine",
        help="ECC 几何变换类型",
    )
    parser.add_argument("--corners-json", required=True, help="手动传入的模板四角坐标 JSON")
    parser.add_argument("--match-threshold", type=float, default=0.0, help="第一轮匹配最低分数")
    parser.add_argument("--fine-match-threshold", type=float, default=0.0, help="第二轮匹配最低分数")
    parser.add_argument("--ultra-match-threshold", type=float, default=0.0, help="第三轮匹配最低分数")
    parser.add_argument("--post-match-threshold", type=float, default=0.5, help="三轮结束后进入 ECC 的最低匹配分数")
    parser.add_argument("--min-ecc", type=float, default=0.75)
    parser.add_argument("--max-objects", type=int, default=2)
    parser.add_argument(
        "--scales",
        default=DEFAULT_COARSE_SCALES,
        help="第一次搜索尺度列表",
    )
    parser.add_argument(
        "--angles",
        default=DEFAULT_COARSE_ANGLES,
        help="第一次搜索角度列表，默认 0 到 355 度、步长 5 度",
    )
    parser.add_argument("--fine-scale-step", type=float, default=0.01)
    parser.add_argument("--fine-angle-step", type=float, default=2.0)
    parser.add_argument("--fine-scale-radius", type=float, default=0.05)
    parser.add_argument("--fine-angle-radius", type=float, default=5.0)
    parser.add_argument("--ultra-scale-step", type=float, default=0.001)
    parser.add_argument("--ultra-angle-step", type=float, default=0.1)
    parser.add_argument("--ultra-scale-radius", type=float, default=0.005)
    parser.add_argument("--ultra-angle-radius", type=float, default=1.0)
    parser.add_argument(
        "--max-coarse-candidates",
        type=int,
        default=0,
        help="每轮最多处理的来源候选数，0 表示不限制",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        template_path = ref.resolve_path(args.template, SCRIPT_DIR, "template.png")
        image_path = ref.resolve_path(args.input, SCRIPT_DIR, "input.png")
        args.input = str(image_path)
        if not template_path.is_file():
            raise FileNotFoundError(f"找不到模板：{template_path}")
        if not image_path.is_file():
            raise FileNotFoundError(f"找不到输入图片：{image_path}")

        template_color = ref.read_image(template_path)
        result_path = real_image_test(args, template_color)
        log(f"[完成] 可视化: {result_path}")
        return 0
    except Exception as error:
        log(f"[错误] {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
