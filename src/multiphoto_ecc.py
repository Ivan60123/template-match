#!/usr/bin/env python3
"""Batch armor keypoint + ECC refinement over a directory of images."""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ref  # noqa: E402
from model_for_ECC import (  # noqa: E402
    ArmorConfig,
    ArmorModel,
    add_processing_arguments,
    config_from_args,
    process_image,
    write_outputs,
)
from template_match import ArmorTemplateLibrary  # noqa: E402


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_WORKERS = 4

_state: dict[str, Any] = {}


def init_worker(model_path: str, template_dir: str, config_dict: dict[str, Any]) -> None:
    cv2.setNumThreads(1)
    config = ArmorConfig(**config_dict)
    model_path_obj = Path(model_path).resolve()
    template_dir_obj = Path(template_dir).resolve()
    _state["model_path"] = model_path_obj
    _state["template_dir"] = template_dir_obj
    _state["config"] = config
    _state["model"] = ArmorModel(model_path_obj, config)
    _state["templates"] = ArmorTemplateLibrary(
        template_dir=template_dir_obj,
        channel=config.channel,
        tags_num=config.tags_num,
        index_mode=config.template_index_mode,
    )


def process_one(job: tuple[Path, Path]) -> tuple[str, int, int]:
    input_path, output_dir = job
    image = ref.read_image(input_path)
    config: ArmorConfig = _state["config"]
    results = process_image(
        image=image,
        model=_state["model"],
        templates=_state["templates"],
        config=config,
    )
    write_outputs(
        source_path=input_path,
        output_dir=output_dir,
        model_path=_state["model_path"],
        template_dir=_state["template_dir"],
        image=image,
        config=config,
        results=results,
    )
    return input_path.name, len(results), sum(1 for item in results if item.accepted)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch armor keypoint + ECC corner refinement",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-dir", required=True, help="Directory of input images")
    parser.add_argument("--output-dir", required=True, help="Directory for result images and JSON")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Worker process count")
    add_processing_arguments(parser)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be greater than 0")

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()
    template_dir = Path(args.template_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {input_dir}")
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")
    if not template_dir.is_dir():
        raise SystemExit(f"Template directory not found: {template_dir}")

    image_paths = sorted(
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise SystemExit(f"No images found in: {input_dir}")

    config = config_from_args(args)
    jobs = [(path, output_dir) for path in image_paths]
    started = time.time()
    completed = 0
    failed = 0
    detected_images = 0
    accepted_total = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(str(model_path), str(template_dir), asdict(config)),
    ) as executor:
        futures = {executor.submit(process_one, job): job[0] for job in jobs}
        for future in as_completed(futures):
            path = futures[future]
            try:
                _, detected_count, accepted_count = future.result()
                completed += 1
                detected_images += int(detected_count > 0)
                accepted_total += accepted_count
                if completed % 20 == 0 or completed == len(jobs):
                    elapsed = time.time() - started
                    print(
                        f"[progress] {completed}/{len(jobs)} images, "
                        f"{detected_images} with candidates, {accepted_total} accepted, "
                        f"{elapsed:.1f}s",
                        flush=True,
                    )
            except Exception as error:  # noqa: BLE001
                failed += 1
                print(f"[failed] {path.name}: {error}", flush=True)

    elapsed = time.time() - started
    print(
        f"[done] processed {completed}/{len(jobs)}, failed {failed}, "
        f"accepted {accepted_total}, elapsed {elapsed:.1f}s, output {output_dir}",
        flush=True,
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
