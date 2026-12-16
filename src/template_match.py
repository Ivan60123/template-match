from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import ref


TemplateKey = str | int


@dataclass
class ArmorTemplate:
    index: TemplateKey
    image: np.ndarray
    brightness: np.ndarray
    corners: np.ndarray
    image_path: Path
    corners_path: Path


class ArmorTemplateLibrary:
    def __init__(
        self,
        template_dir: Path,
        channel: str = "v",
        tags_num: int = 9,
        index_mode: str = "armor",
    ) -> None:
        if index_mode not in ("armor", "class_id", "tag"):
            raise ValueError(f"Unknown template index mode: {index_mode}")
        if tags_num <= 0:
            raise ValueError("tags_num must be positive")
        self.template_dir = Path(template_dir).expanduser().resolve()
        self.channel = channel
        self.tags_num = int(tags_num)
        self.index_mode = index_mode
        self._cache: dict[TemplateKey, ArmorTemplate] = {}

    def candidate_indexes(self, color_id: int, tag_id: int) -> list[TemplateKey]:
        if self.index_mode == "class_id":
            return [int(color_id) * self.tags_num + int(tag_id)]
        if self.index_mode == "tag":
            return [int(tag_id)]

        tag = int(tag_id)
        if tag == 0:
            return ["sb"]
        if tag == 1:
            return ["B1", "1"]
        if tag == 2:
            return ["2", "B2"]
        if tag in (3, 4, 5):
            return [str(tag), f"B{tag}"]
        if tag == 6:
            return ["qsz"]
        if tag == 7:
            return ["djd"]
        if tag == 8:
            return ["xjd"]
        return [str(tag), f"B{tag}"]

    def resolve_index(self, color_id: int, tag_id: int) -> TemplateKey:
        return self.candidate_indexes(color_id, tag_id)[0]

    def expected_paths(self, index: TemplateKey) -> tuple[Path, Path]:
        if isinstance(index, str):
            return (
                self.template_dir / f"{index}.png",
                self.template_dir / f"{index}.json",
            )
        return (
            self.template_dir / f"template_armor_{int(index)}.png",
            self.template_dir / f"corner_armor_{int(index)}.json",
        )

    def get(self, index: TemplateKey) -> ArmorTemplate:
        if isinstance(index, str):
            index = index.strip()
        else:
            index = int(index)
        cached = self._cache.get(index)
        if cached is not None:
            return cached

        image_path, corners_path = self.expected_paths(index)
        if not image_path.is_file() or not corners_path.is_file():
            raise FileNotFoundError(
                f"Template for index {index} not found: {image_path} and {corners_path}"
            )

        image = ref.read_image(image_path)
        corners = ref.parse_corners_file(corners_path)
        if not ref.is_convex_polygon(corners):
            raise ValueError(f"Template corners are not a valid convex quadrilateral: {corners_path}")
        brightness = ref.brightness_image(image, self.channel)
        brightness = cv2.GaussianBlur(brightness, (3, 3), 0)

        template = ArmorTemplate(
            index=index,
            image=image,
            brightness=brightness,
            corners=corners,
            image_path=image_path,
            corners_path=corners_path,
        )
        self._cache[index] = template
        return template
