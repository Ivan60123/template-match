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


def log(message: str) -> None:
    print(message, flush=True)

#图像预处理：转换颜色通道，轻微模糊
def prepare_for_match(image: np.ndarray, channel: str = "v") -> np.ndarray:

    gray = ref.brightness_image(image, channel)

    return cv2.GaussianBlur(gray, (3, 3), 0)


def refine_candidates_local(
    image_gray: np.ndarray,
    template_gray: np.ndarray,
    source_candidates: Sequence[ref.Candidate],
    scale_step: float,
    angle_step: float,
    scale_radius: float,
    angle_radius: float,
    match_threshold: float, #模板匹配筛选的最低分数
    max_candidates: int,
) -> list[ref.Candidate]:
    """在当前候选附近做局部多尺度、多角度精搜。"""
    #对候选目标排序，按照相似度从高到低，取前max_candidates个
    source_candidates = sorted(
        source_candidates,
        key=lambda item: item.match_score,
        reverse=True,
    )[:max_candidates]

    candidates: list[ref.Candidate] = []

#先扩展一下ROI区域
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
        local_candidates.sort(key=lambda item: item.match_score, reverse=True)
        best = local_candidates[0]
        best.x += x0
        best.y += y0
        candidates.append(best)

    return ref.nms_candidates(candidates, threshold=0.35)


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

    # 第二轮：1% 尺度、2° 角度。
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

    # 第三轮：0.25% 尺度、0.5° 角度。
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

    return ref.refine_and_deduplicate(
        candidates=fine_candidates,
        image_gray=image_gray,
        template_gray=template_gray,
        template_corners=template_corners,
        motion_type=motion,
        max_iterations=1000,
        epsilon=1e-7,
        gauss_filter_size=5,
        min_ecc_score=min_ecc,
        max_objects=max_objects,
    )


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

    log(f"[ECC ] motion={args.motion}, min_score={args.min_ecc}")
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
    parser.add_argument("--match-threshold", type=float, default=0.50, help="粗搜 matchTemplate 最低分数")
    parser.add_argument("--fine-match-threshold", type=float, default=0.70, help="第二次精搜最低分数")
    parser.add_argument("--ultra-match-threshold", type=float, default=0.789, help="第三次精搜最低分数")
    parser.add_argument("--min-ecc", type=float, default=0.75)
    parser.add_argument("--max-objects", type=int, default=2)
    parser.add_argument(
        "--scales",
        default="0.10,0.12,0.14,0.16,0.18,0.20,0.22,0.24,0.26,0.28,0.30,0.32,0.34,0.36,0.38,0.40,0.42,0.44,0.46,0.48,0.50,0.52,0.54,0.56,0.58,0.60,0.62,0.64,0.66,0.68,0.70,0.72,0.74,0.76,0.78,0.80,0.82,0.84,0.86,0.88,0.90",
        help="第一次搜索尺度列表",
    )
    parser.add_argument(
        "--angles",
        default="0,10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,160,170,180,190,200,210,220,230,240,250,260,270,280,290,300,310,320,330,340,350,360",
        help="第一次搜索角度列表",
    )
    parser.add_argument("--fine-scale-step", type=float, default=0.01)
    parser.add_argument("--fine-angle-step", type=float, default=2.0)
    parser.add_argument("--fine-scale-radius", type=float, default=0.05)
    parser.add_argument("--fine-angle-radius", type=float, default=5.0)
    parser.add_argument("--ultra-scale-step", type=float, default=0.001)
    parser.add_argument("--ultra-angle-step", type=float, default=0.1)
    parser.add_argument("--ultra-scale-radius", type=float, default=0.005)
    parser.add_argument("--ultra-angle-radius", type=float, default=1.0)
    parser.add_argument("--max-coarse-candidates", type=int, default=5)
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
