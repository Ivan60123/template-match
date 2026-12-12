#!/usr/bin/env python3
"""Batch-run the model_for_ECC pipeline over a directory of images."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODEL_PYTHON_DIR = PROJECT_DIR / "model" / "python"

for directory in (SCRIPT_DIR, MODEL_PYTHON_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import ref  # noqa: E402
from model_for_ECC import (  # noqa: E402
    DEFAULT_ECC_EPSILON,
    DEFAULT_ECC_GAUSS_SIZE,
    DEFAULT_ECC_MAX_ITERATIONS,
    DEFAULT_MAX_OBJECTS,
    DEFAULT_MIN_ECC,
    DEFAULT_MIN_MODEL_SCORE,
    DEFAULT_MODEL_POLICY,
    DEFAULT_PROVIDER,
    DEFAULT_ROI_MARGIN,
    DEFAULT_TOPK,
    MOTION_MAP,
    draw_results,
    process_image,
)
from rune_model import DEFAULT_MODEL, RuneModel  # noqa: E402


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
DEFAULT_WORKERS = 12

_state: dict = {}


def init_worker(template_path: str, corners_path: str) -> None:
    cv2.setNumThreads(1)
    _state["template"] = ref.read_image(Path(template_path))
    _state["corners"] = ref.parse_corners_file(Path(corners_path))
    _state["model"] = RuneModel(
        str(DEFAULT_MODEL),
        provider=DEFAULT_PROVIDER,
        policy=DEFAULT_MODEL_POLICY,
        topk=DEFAULT_TOPK,
    )


def payload(image_path: Path, results) -> dict:
    detections = []
    for result in results:
        detections.append(
            {
                "name": result.model_name,
                "class_id": int(result.detection.get("class_id", -1)),
                "tag_id": int(result.detection.get("tag_id", -1)),
                "color_id": int(result.detection.get("color_id", -1)),
                "corners": (
                    result.corners.round(4).tolist()
                    if result.corners is not None
                    else None
                ),
                "ecc_score": result.ecc_score,
                "status": result.status,
            }
        )
    return {"image": image_path.name, "detections": detections}


def process_one(job: tuple[Path, Path, str, str, float, int, int, float]) -> tuple[str, int]:
    (
        image_path,
        output_dir,
        channel,
        motion,
        min_ecc,
        button,
        max_iterations,
        epsilon,
    ) = job

    image = ref.read_image(image_path)
    accepted, _ = process_image(
        image=image,
        template_color=_state["template"],
        template_corners=_state["corners"],
        model=_state["model"],
        channel=channel,
        motion=motion,
        min_ecc=min_ecc,
        button=button,
        max_objects=DEFAULT_MAX_OBJECTS,
        min_model_score=DEFAULT_MIN_MODEL_SCORE,
        max_iterations=max_iterations,
        epsilon=epsilon,
        gauss_filter_size=DEFAULT_ECC_GAUSS_SIZE,
        roi_margin=DEFAULT_ROI_MARGIN,
    )

    output_image = output_dir / f"{image_path.stem}.png"
    output_json = output_dir / f"{image_path.stem}.json"
    if accepted:
        ref.write_image(output_image, draw_results(image, accepted))
    else:
        ref.write_image(output_image, image)
    output_json.write_text(
        json.dumps(payload(image_path, accepted), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return image_path.stem, len(accepted)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量调用 model_for_ECC 检测目录中的图片",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--template", required=True, help="模板图片路径")
    parser.add_argument("--corners-json", required=True, help="模板四角 JSON 路径")
    parser.add_argument("--input-dir", required=True, help="输入图片目录")
    parser.add_argument("--output-dir", required=True, help="输出根目录")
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
    parser.add_argument(
        "--ecc-max-iterations",
        type=int,
        default=DEFAULT_ECC_MAX_ITERATIONS,
        help="ECC 最大迭代次数",
    )
    parser.add_argument(
        "--ecc-epsilon",
        type=float,
        default=DEFAULT_ECC_EPSILON,
        help="ECC 收敛精度阈值",
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="并行进程数")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise SystemExit("--workers 必须大于 0")

    template_path = Path(args.template).expanduser().resolve()
    corners_path = Path(args.corners_json).expanduser().resolve()
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not template_path.is_file():
        raise SystemExit(f"找不到模板：{template_path}")
    if not corners_path.is_file():
        raise SystemExit(f"找不到角点文件：{corners_path}")
    if not input_dir.is_dir():
        raise SystemExit(f"找不到输入目录：{input_dir}")

    image_paths = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise SystemExit(f"输入目录中没有图片：{input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            path,
            output_dir,
            args.channel,
            args.motion,
            args.min_ecc,
            args.button,
            args.ecc_max_iterations,
            args.ecc_epsilon,
        )
        for path in image_paths
    ]

    started = time.time()
    completed = 0
    failed = 0
    detected_images = 0
    target_count = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(str(template_path), str(corners_path)),
    ) as executor:
        futures = {executor.submit(process_one, job): job[0] for job in jobs}
        for future in as_completed(futures):
            path = futures[future]
            try:
                _, count = future.result()
                completed += 1
                detected_images += int(count > 0)
                target_count += count
                if completed % 20 == 0 or completed == len(image_paths):
                    elapsed = time.time() - started
                    print(
                        f"[进度] {completed}/{len(image_paths)} "
                        f"有目标图片 {detected_images} 目标 {target_count} "
                        f"用时 {elapsed:.1f}s",
                        flush=True,
                    )
            except Exception as error:  # noqa: BLE001
                failed += 1
                print(f"[失败] {path.name}: {error}", flush=True)

    elapsed = time.time() - started
    print(
        f"[完成] 处理 {completed} 张，失败 {failed} 张，"
        f"有目标图片 {detected_images} 张，目标 {target_count} 个，"
        f"用时 {elapsed:.1f}s，输出 {output_dir}",
        flush=True,
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
