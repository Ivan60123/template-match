#!/usr/bin/env python3
"""
template1.png 直接掩膜匹配临时测试脚本
=====================================

用途
----
这是一个独立测试脚本，不会修改 ref.py 或 energy_template_lab.py。

它直接使用 template1.png 作为完整模板，并完成以下步骤：

1. 从 template1.png 中提取红色结构，得到“扇叶 + 矩形灯臂”的结构掩膜；
2. 从测试图中提取橙红色结构；
3. 用 HoughCircles 找到可能的圆形目标，缩小模板搜索范围；
4. 在局部 ROI 内对 template1.png 红色掩膜做多尺度、多角度匹配；
5. 使用源码 ref.refine_candidate() 进行 ECC 仿射精修；
6. 使用 corner1.json 中的 P0~P3 绘制细线可视化；
7. 对多张图片或视频帧输出结果图和汇总 JSON。

该脚本和正式代码的区别
----------------------
正式代码 energy_template_lab.py 使用亮度通道 V 做模板匹配；
本脚本为了提高 template1.png 与实拍灯臂的匹配稳定性，使用颜色结构掩膜。
因此它只适合作为测试工具，不能视为正式算法。

运行说明
--------
当前机器上推荐使用 /usr/bin/python3，因为它已经安装了 OpenCV；
如果直接执行 python3 时提示 No module named cv2，请改用下面的命令。

1. 测试单张图片：

   /usr/bin/python3 ai_temp.py \
       --template template1.png \
       --corner corner1.json \
       --images test.jpg

2. 测试多张图片：

   /usr/bin/python3 ai_temp.py \
       --template template1.png \
       --corner corner1.json \
       --images a.jpg b.jpg c.jpg

3. 测试视频中的指定帧：

   /usr/bin/python3 ai_temp.py \
       --template template1.png \
       --corner corner1.json \
       --video /path/to/video.mp4 \
       --frames 320,420,520,680,1200,1280,1600,1756

4. 指定输出目录：

   /usr/bin/python3 ai_temp.py \
       --template template1.png \
       --corner corner1.json \
       --images test.jpg \
       --output-dir output_video/my_test

默认输出目录为：
    output_video/template1_test/ai_temp_results

注意
----
- 本脚本依赖同目录下的 ref.py。
- 扇叶中心和直径会从当前模板的红色掩膜中自动识别。
- Hough 圆心只用于缩小搜索区域，最终结果仍由模板匹配和 ECC 决定。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

# 保证无论从哪里运行脚本，都能导入同一个目录下的 ref.py。
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ref  # noqa: E402


# ---------------------------------------------------------------------------
# 默认参数
# ---------------------------------------------------------------------------

# 扇叶中心、扇叶直径不再写死。
# 脚本会根据当前模板的红色连通域自动识别扇叶几何，
# 因此模板更换尺寸或重新裁剪后仍然可以直接使用。

# 模板匹配的尺度浮动范围。最终尺度 = Hough 估算尺度 × 下列系数。
SCALE_FACTORS = (0.70, 0.80, 0.90, 1.00, 1.10, 1.20)

# 模板旋转搜索步长。10° 意味着搜索 0, 10, 20, ..., 350°。
ANGLE_STEP_DEG = 10

# 模板匹配最低分。低于该分数的候选不会进入 ECC。
DEFAULT_MATCH_THRESHOLD = 0.50

# Hough 圆环上的橙色像素最低占比。用于去掉大量非圆形候选。
DEFAULT_RING_DENSITY = 0.30

# ECC 最低分。低于该分数时不会接受目标。
DEFAULT_MIN_ECC = 0.75

# ECC 固定参数，和当前正式代码保持一致。
ECC_MAX_ITERATIONS = 1000
ECC_EPSILON = 1e-7
ECC_GAUSS_SIZE = 5

# 每帧最多输出目标数。
DEFAULT_MAX_OBJECTS = 2

# 同一个目标被多个候选重复检出时，用于去重的多边形 IoU 阈值。
DEDUP_IOU_THRESHOLD = 0.35

# Hough 参数。
HOUGH_DP = 1.2
HOUGH_MIN_DIST = 50
HOUGH_PARAM1 = 80
HOUGH_PARAM2 = 14
HOUGH_MIN_RADIUS = 25
HOUGH_MAX_RADIUS = 100


# ---------------------------------------------------------------------------
# 基础图像处理
# ---------------------------------------------------------------------------

def extract_template_mask(template_bgr: np.ndarray) -> np.ndarray:
    """
    从 template1.png 提取红色结构掩膜。

    掩膜包含：
    - 圆形扇叶；
    - 内部圆环和十字结构；
    - 下方矩形灯臂。

    返回值是单通道 0/255 图像。
    """
    hsv = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2HSV)

    # OpenCV 的 Hue 范围是 0~179。
    # 红色分布在 Hue=0 附近和 Hue=179 附近，因此分两段提取。
    red_low = cv2.inRange(
        hsv,
        np.array([0, 80, 40], dtype=np.uint8),
        np.array([15, 255, 255], dtype=np.uint8),
    )
    red_high = cv2.inRange(
        hsv,
        np.array([165, 80, 40], dtype=np.uint8),
        np.array([179, 255, 255], dtype=np.uint8),
    )
    return cv2.bitwise_or(red_low, red_high)


def extract_fan_geometry(template_mask: np.ndarray) -> tuple[float, float, float]:
    """
    从模板红色掩膜中自动识别圆形扇叶的中心和直径。

    选择规则：
    - 外接框尽量接近正方形；
    - 连通域面积足够大；
    - 位于图像上半部分。

    返回：
        (扇叶中心x, 扇叶中心y, 扇叶直径)

    这样即使 template1.png 被裁剪、缩放，或者换成
    template1_red_only_black.png，脚本也不依赖旧的写死坐标。
    """
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        template_mask,
        connectivity=8,
    )
    image_h, image_w = template_mask.shape
    candidates: list[tuple[float, float, float, float, int, int, int]] = []

    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < 1000 or width < 20 or height < 20:
            continue

        aspect = width / float(height)
        # 扇叶外轮廓应接近正方形；矩形灯臂的宽高比明显偏离 1。
        square_error = abs(math.log(max(aspect, 1e-6)))
        if square_error > 0.25:
            continue

        # 扇叶位于模板上半部分。
        if y + height / 2.0 > image_h * 0.60:
            continue

        center_x, center_y = centroids[index]
        diameter = (width + height) / 2.0
        # 面积、方形程度和位置共同决定得分。
        score = area / (1.0 + square_error * 3.0)
        candidates.append(
            (
                score,
                float(center_x),
                float(center_y),
                float(diameter),
                int(x),
                int(y),
                int(area),
            )
        )

    if not candidates:
        raise ValueError("无法从模板红色掩膜中自动识别扇叶区域")

    candidates.sort(reverse=True)
    _, center_x, center_y, diameter, _, _, _ = candidates[0]
    print(
        f"[模板几何] 扇叶中心=({center_x:.2f},{center_y:.2f}) "
        f"直径={diameter:.2f}",
        flush=True,
    )
    return center_x, center_y, diameter


def extract_scene_mask(image_bgr: np.ndarray) -> np.ndarray:
    """
    从实拍测试图中提取橙红色发光区域。

    实拍目标是橙红色，和 template1.png 的红色不完全相同，
    所以这里使用更宽的 Hue 范围 0~45。
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(
        hsv,
        np.array([0, 90, 60], dtype=np.uint8),
        np.array([45, 255, 255], dtype=np.uint8),
    )


def blur_mask(mask: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    """
    对二值掩膜做高斯模糊。

    直接使用 0/255 二值图做 matchTemplate 时，局部响应会很尖锐。
    模糊后能让相邻的灯珠、抗锯齿边缘形成连续的响应区域，匹配更稳定。
    """
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)


# ---------------------------------------------------------------------------
# Hough 候选区域
# ---------------------------------------------------------------------------

def find_hough_regions(
    scene_mask: np.ndarray,
    ring_density_min: float,
) -> list[tuple[float, int, int, int]]:
    """
    在橙色掩膜中寻找可能的圆形目标。

    返回格式：
        [(圆环密度, 圆心x, 圆心y, 半径), ...]

    这里的“Hough 候选”不是最终目标，只是给模板匹配指定局部搜索区域。
    """
    # 先做闭运算，把点状灯带和轮廓上的小断裂连接起来，
    # 让 HoughCircles 更容易检测到完整圆环。
    closed = cv2.morphologyEx(
        scene_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )

    circles = cv2.HoughCircles(
        closed,
        cv2.HOUGH_GRADIENT,
        dp=HOUGH_DP,
        minDist=HOUGH_MIN_DIST,
        param1=HOUGH_PARAM1,
        param2=HOUGH_PARAM2,
        minRadius=HOUGH_MIN_RADIUS,
        maxRadius=HOUGH_MAX_RADIUS,
    )
    if circles is None:
        return []

    height, width = scene_mask.shape
    grid_y, grid_x = np.ogrid[:height, :width]
    scored: list[tuple[float, int, int, int]] = []

    for cx, cy, radius in np.round(circles[0]).astype(int):
        # 检查检测圆的外环是否真的有足够多的橙色像素。
        # 这样可以过滤掉由文字、灯带和背景纹理形成的假圆。
        distance = np.sqrt((grid_x - cx) ** 2 + (grid_y - cy) ** 2)
        ring_width = max(2.0, 0.08 * radius)
        ring = np.abs(distance - radius) <= ring_width
        density = float(scene_mask[ring].mean() / 255.0)

        if density >= ring_density_min:
            scored.append((density, cx, cy, radius))

    # 圆环密度高的优先保留。
    scored.sort(reverse=True)

    # 对圆心非常接近的圆去重，避免同一目标产生多个 Hough 区域。
    kept: list[tuple[float, int, int, int]] = []
    for density, cx, cy, radius in scored:
        duplicate = any(
            math.hypot(cx - old_cx, cy - old_cy) <= max(radius, old_radius)
            for _, old_cx, old_cy, old_radius in kept
        )
        if not duplicate:
            kept.append((density, cx, cy, radius))

    # 一张图最多处理 5 个区域，避免误检太多导致速度过慢。
    return kept[:5]


# ---------------------------------------------------------------------------
# 模板匹配和 ECC
# ---------------------------------------------------------------------------

def find_best_candidate_in_region(
    image_mask_blur: np.ndarray,
    template_mask_blur: np.ndarray,
    image_shape: tuple[int, int],
    region: tuple[float, int, int, int],
    match_threshold: float,
    fan_center_x: float,
    fan_center_y: float,
    fan_diameter: float,
) -> ref.Candidate | None:
    """
    在一个 Hough 圆附近做局部多尺度、多角度模板匹配。

    只用 Hough 圆心确定“去哪里找”，真正的目标位置、尺度和角度
    仍然由 template1.png 的红色结构匹配结果决定。
    """
    _, cx, cy, radius = region
    estimated_scale = 2.0 * radius / fan_diameter

    # 完整模板的预测尺寸。
    template_h, template_w = template_mask_blur.shape
    predicted_w = template_w * estimated_scale
    predicted_h = template_h * estimated_scale

    # 给局部 ROI 留出额外空间，防止目标只占 ROI 一部分导致匹配失败。
    margin = 90
    roi_x0 = max(0, int(cx - fan_center_x * estimated_scale - margin))
    roi_y0 = max(0, int(cy - fan_center_y * estimated_scale - margin))
    roi_x1 = min(image_shape[1], int(cx - fan_center_x * estimated_scale + predicted_w + margin))
    roi_y1 = min(image_shape[0], int(cy - fan_center_y * estimated_scale + predicted_h + margin))

    roi = image_mask_blur[roi_y0:roi_y1, roi_x0:roi_x1]
    if roi.size == 0:
        return None

    best: tuple[float, int, float, int, int, int, int] | None = None
    temp_h, temp_w = template_mask_blur.shape

    # 对完整 template1 红色掩膜做全角度搜索。
    # 矩形灯臂会打破扇叶的四重对称，因此角度结果通常能确定正确相位。
    for angle in range(0, 360, ANGLE_STEP_DEG):
        rotation = cv2.getRotationMatrix2D((temp_w / 2.0, temp_h / 2.0), angle, 1.0)
        cos_value = abs(math.cos(math.radians(angle)))
        sin_value = abs(math.sin(math.radians(angle)))
        rotated_w = int(temp_h * sin_value + temp_w * cos_value)
        rotated_h = int(temp_h * cos_value + temp_w * sin_value)
        rotation[0, 2] += rotated_w / 2.0 - temp_w / 2.0
        rotation[1, 2] += rotated_h / 2.0 - temp_h / 2.0

        rotated = cv2.warpAffine(
            template_mask_blur,
            rotation,
            (rotated_w, rotated_h),
            flags=cv2.INTER_LINEAR,
        )

        for scale_factor in SCALE_FACTORS:
            scale = estimated_scale * scale_factor
            resized_w = round(rotated_w * scale)
            resized_h = round(rotated_h * scale)

            # 模板比 ROI 大时无法匹配。
            if resized_w > roi.shape[1] or resized_h > roi.shape[0]:
                continue

            resized = cv2.resize(
                rotated,
                (resized_w, resized_h),
                interpolation=cv2.INTER_AREA,
            )
            response = cv2.matchTemplate(
                roi,
                resized,
                cv2.TM_CCOEFF_NORMED,
            )
            _, max_score, _, max_location = cv2.minMaxLoc(response)

            if max_score < match_threshold:
                continue

            if best is None or max_score > best[0]:
                best = (
                    float(max_score),
                    angle,
                    float(scale),
                    int(max_location[0] + roi_x0),
                    int(max_location[1] + roi_y0),
                    int(resized_w),
                    int(resized_h),
                )

    if best is None:
        return None

    match_score, angle, scale, x, y, width, height = best
    return ref.Candidate(
        x=x,
        y=y,
        width=width,
        height=height,
        scale=scale,
        angle=angle,
        match_score=match_score,
    )


def refine_candidates(
    image_mask: np.ndarray,
    template_mask: np.ndarray,
    corners: np.ndarray,
    candidates: Iterable[ref.Candidate],
    min_ecc_score: float,
) -> list[ref.Candidate]:
    """
    使用源码 ref.refine_candidate() 对候选做 ECC 仿射精修。

    注意：
    - 这里传入的是红色/橙色结构掩膜，不是彩色原图；
    - ECC 成功后，ref.refine_candidate() 会把 P0~P3 转换到测试图坐标。
    """
    accepted: list[ref.Candidate] = []

    for candidate in candidates:
        refined = ref.refine_candidate(
            image_gray=image_mask,
            template_gray=template_mask,
            template_corners=corners,
            candidate=candidate,
            motion_type="affine",
            max_iterations=ECC_MAX_ITERATIONS,
            epsilon=ECC_EPSILON,
            gauss_filter_size=ECC_GAUSS_SIZE,
            min_ecc_score=min_ecc_score,
        )
        if refined.status == "accepted" and refined.corners is not None:
            accepted.append(refined)

    # ECC 分数高的优先，其次参考模板匹配分数。
    accepted.sort(
        key=lambda item: (
            item.ecc_score if item.ecc_score is not None else -1.0,
            item.match_score,
        ),
        reverse=True,
    )
    return accepted


def deduplicate_candidates(
    candidates: Iterable[ref.Candidate],
    max_objects: int,
) -> list[ref.Candidate]:
    """
    去掉同一目标产生的重复候选，并限制每帧最大输出数量。
    """
    kept: list[ref.Candidate] = []

    for candidate in candidates:
        if candidate.corners is None:
            continue

        duplicated = any(
            ref.polygon_iou(candidate.corners, other.corners) > DEDUP_IOU_THRESHOLD
            for other in kept
            if other.corners is not None
        )
        if duplicated:
            continue

        kept.append(candidate)
        if len(kept) >= max_objects:
            break

    return kept


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------

def candidate_transform_matrix(
    candidate: ref.Candidate,
    template_mask: np.ndarray,
    image_mask: np.ndarray,
) -> tuple[float, np.ndarray] | None:
    """
    重新组合候选从模板坐标到测试图坐标的完整变换矩阵。

    矩阵顺序：
        平移
        × ECC 仿射
        × 尺度
        × 旋转

    该矩阵用于把 template1.png 的所有红色轮廓绘制到测试图中。
    """
    rotated, rotation = ref.rotate_template(template_mask, float(candidate.angle))
    rotated_h, rotated_w = rotated.shape
    scale_x = float(candidate.width) / float(rotated_w)
    scale_y = float(candidate.height) / float(rotated_h)

    resized = cv2.resize(rotated, (candidate.width, candidate.height))
    roi = image_mask[
        candidate.y : candidate.y + candidate.height,
        candidate.x : candidate.x + candidate.width,
    ]

    ecc = ref.ecc_warp(
        template_gray=resized,
        roi_gray=roi,
        motion_type="affine",
        max_iterations=ECC_MAX_ITERATIONS,
        epsilon=ECC_EPSILON,
        gauss_filter_size=ECC_GAUSS_SIZE,
    )
    if ecc is None:
        return None

    ecc_score, ecc_warp = ecc

    translation = np.array(
        [[1.0, 0.0, candidate.x], [0.0, 1.0, candidate.y], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ecc_matrix = np.vstack([ecc_warp, [0.0, 0.0, 1.0]])
    scale_matrix = np.array(
        [[scale_x, 0.0, 0.0], [0.0, scale_y, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rotation_matrix = np.vstack([rotation, [0.0, 0.0, 1.0]])

    matrix = translation @ ecc_matrix @ scale_matrix @ rotation_matrix
    return float(ecc_score), matrix


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """把 N×2 的二维点通过 3×3 变换矩阵映射到测试图坐标。"""
    homogeneous = np.c_[points, np.ones(len(points), dtype=np.float64)]
    transformed = (matrix @ homogeneous.T).T
    return transformed[:, :2]


def render_thin_result(
    image_bgr: np.ndarray,
    candidates: Iterable[ref.Candidate],
    template_mask: np.ndarray,
    image_mask: np.ndarray,
    frame_index: int | None,
) -> tuple[np.ndarray, list[dict]]:
    """
    绘制细线结果图。

    线条使用 1 像素、关闭抗锯齿，避免当前分辨率下看起来过粗。
    P0~P3 使用半径 3 像素的小圆点。
    """
    output = image_bgr.copy()

    # 提取 template1.png 红色结构的全部轮廓。
    contours, _ = cv2.findContours(
        template_mask,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE,
    )
    template_contours = [
        contour.reshape(-1, 2).astype(np.float64)
        for contour in contours
        if len(contour) >= 3
    ]

    point_colors = [
        (0, 255, 255),   # P0：黄
        (255, 255, 0),   # P1：青
        (255, 0, 255),   # P2：品红
        (0, 165, 255),   # P3：橙
    ]
    saved: list[dict] = []

    for candidate in candidates:
        matrix_result = candidate_transform_matrix(candidate, template_mask, image_mask)
        if matrix_result is None:
            continue
        ecc_score, matrix = matrix_result

        # 绘制完整 template1 红色结构轮廓。
        for contour in template_contours:
            transformed = transform_points(contour, matrix)
            cv2.polylines(
                output,
                [transformed.round().astype(np.int32).reshape(-1, 1, 2)],
                isClosed=True,
                color=(0, 255, 0),
                thickness=1,
                lineType=cv2.LINE_8,
            )

        # candidate.corners 已经在 ECC 中变换到了测试图坐标，
        # 这里直接绘制，不能再次乘矩阵。
        corner_points = np.asarray(candidate.corners, dtype=np.float64)
        for point_index, (point, name) in enumerate(
            zip(corner_points, ("P0", "P1", "P2", "P3"))
        ):
            color = point_colors[point_index]
            point_int = tuple(np.round(point).astype(int))
            cv2.circle(output, point_int, 3, color, -1, cv2.LINE_8)
            cv2.putText(
                output,
                name,
                (point_int[0] + 4, point_int[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                color,
                1,
                cv2.LINE_8,
            )

        score_text = (
            f"angle={candidate.angle:.0f} "
            f"match={candidate.match_score:.3f} "
            f"ecc={ecc_score:.3f}"
        )
        cv2.putText(
            output,
            score_text,
            (int(candidate.x), max(15, int(candidate.y) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (0, 255, 0),
            1,
            cv2.LINE_8,
        )

        saved.append(
            {
                "angle": float(candidate.angle),
                "match_score": float(candidate.match_score),
                "ecc_score": float(ecc_score),
                "scale": float(candidate.scale),
                "corners": corner_points.tolist(),
            }
        )

    title = "detections {}".format(len(saved))
    if frame_index is not None:
        title = "frame {:04d}  {}".format(frame_index, title)

    cv2.putText(
        output,
        title,
        (18, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_8,
    )
    return output, saved


# ---------------------------------------------------------------------------
# 单帧检测总流程
# ---------------------------------------------------------------------------

def detect_one_image(
    image_bgr: np.ndarray,
    template_mask: np.ndarray,
    corners: np.ndarray,
    match_threshold: float,
    ring_density_min: float,
    min_ecc_score: float,
    max_objects: int,
    fan_center_x: float,
    fan_center_y: float,
    fan_diameter: float,
) -> tuple[list[ref.Candidate], np.ndarray, dict]:
    """
    对一张图片完成 Hough 候选、模板匹配、ECC 和去重。

    返回：
    - 最终目标列表；
    - 测试图橙色掩膜，供后续可视化使用；
    - 调试统计信息。
    """
    image_mask = extract_scene_mask(image_bgr)
    template_mask_blur = blur_mask(template_mask)
    image_mask_blur = blur_mask(image_mask)

    regions = find_hough_regions(image_mask, ring_density_min)

    candidates: list[ref.Candidate] = []
    for region in regions:
        candidate = find_best_candidate_in_region(
            image_mask_blur=image_mask_blur,
            template_mask_blur=template_mask_blur,
            image_shape=image_bgr.shape[:2],
            region=region,
            match_threshold=match_threshold,
            fan_center_x=fan_center_x,
            fan_center_y=fan_center_y,
            fan_diameter=fan_diameter,
        )
        if candidate is not None:
            candidates.append(candidate)

    accepted = refine_candidates(
        image_mask=image_mask,
        template_mask=template_mask,
        corners=corners,
        candidates=candidates,
        min_ecc_score=min_ecc_score,
    )
    final = deduplicate_candidates(accepted, max_objects=max_objects)

    debug = {
        "hough_regions": [
            {
                "ring_density": float(density),
                "cx": int(cx),
                "cy": int(cy),
                "radius": int(radius),
            }
            for density, cx, cy, radius in regions
        ],
        "template_match_candidates": len(candidates),
        "ecc_accepted": len(accepted),
        "final_objects": len(final),
    }
    return final, image_mask, debug


# ---------------------------------------------------------------------------
# 输出整理
# ---------------------------------------------------------------------------

def make_contact_sheet(
    effect_images: list[np.ndarray],
    output_path: Path,
    columns: int = 4,
    cell_width: int = 480,
    cell_height: int = 288,
) -> None:
    """把多帧结果拼成一张 4 列总览图。"""
    if not effect_images:
        return

    thumbnails = [
        cv2.resize(image, (cell_width, cell_height), interpolation=cv2.INTER_AREA)
        for image in effect_images
    ]

    blank = np.zeros((cell_height, cell_width, 3), dtype=np.uint8)
    while len(thumbnails) % columns != 0:
        thumbnails.append(blank.copy())

    rows = [
        np.hstack(thumbnails[index : index + columns])
        for index in range(0, len(thumbnails), columns)
    ]
    contact_sheet = np.vstack(rows)
    ref.write_image(output_path, contact_sheet)


def build_parser() -> argparse.ArgumentParser:
    """创建命令行参数。"""
    parser = argparse.ArgumentParser(
        description="直接使用 template1.png 红色结构掩膜进行 Hough + 模板匹配 + ECC 测试",
    )
    parser.add_argument(
        "--template",
        default=str(SCRIPT_DIR / "template1.png"),
        help="完整模板路径，默认使用当前目录下的 template1.png",
    )
    parser.add_argument(
        "--corner",
        default=str(SCRIPT_DIR / "corner1.json"),
        help="P0~P3 角点 JSON 路径",
    )
    parser.add_argument(
        "--images",
        nargs="+",
        default=None,
        help="一张或多张测试图片路径",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="视频路径；需要和 --frames 一起使用",
    )
    parser.add_argument(
        "--frames",
        default="",
        help="视频帧号，逗号分隔，例如 320,420,520,680",
    )
    parser.add_argument(
        "--output-dir",
        default=str(SCRIPT_DIR / "output_video/template1_test/ai_temp_results"),
        help="结果输出目录",
    )
    parser.add_argument(
        "--match-threshold",
        type=float,
        default=DEFAULT_MATCH_THRESHOLD,
        help="模板匹配最低分",
    )
    parser.add_argument(
        "--ring-density",
        type=float,
        default=DEFAULT_RING_DENSITY,
        help="Hough 圆环橙色像素最低密度",
    )
    parser.add_argument(
        "--min-ecc",
        type=float,
        default=DEFAULT_MIN_ECC,
        help="ECC 最低接受分数",
    )
    parser.add_argument(
        "--max-objects",
        type=int,
        default=DEFAULT_MAX_OBJECTS,
        help="每帧最多保留目标数",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.images and not args.video:
        parser.error("请至少提供 --images 或 --video")

    template_path = Path(args.template).expanduser().resolve()
    corner_path = Path(args.corner).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    template_bgr = ref.read_image(template_path)
    corners = ref.parse_corners_file(corner_path)
    template_mask = extract_template_mask(template_bgr)
    fan_center_x, fan_center_y, fan_diameter = extract_fan_geometry(template_mask)

    # 收集统一格式的任务：任务名、OpenCV 图像。
    jobs: list[tuple[str, np.ndarray, int | None]] = []

    if args.images:
        for image_text in args.images:
            image_path = Path(image_text).expanduser().resolve()
            if not image_path.is_file():
                raise FileNotFoundError(f"找不到测试图片：{image_path}")
            jobs.append((image_path.stem, ref.read_image(image_path), None))

    if args.video:
        video_path = Path(args.video).expanduser().resolve()
        frame_indices = [
            int(value.strip())
            for value in args.frames.split(",")
            if value.strip()
        ]
        if not frame_indices:
            parser.error("使用 --video 时必须提供 --frames")

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError(f"无法打开视频：{video_path}")

        for frame_index in frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                print(f"[警告] 无法读取视频帧 {frame_index}", flush=True)
                continue
            jobs.append((f"{video_path.stem}_f{frame_index:04d}", frame, frame_index))
        capture.release()

    all_results: list[dict] = []
    effect_images: list[np.ndarray] = []

    for name, image_bgr, frame_index in jobs:
        final, image_mask, debug = detect_one_image(
            image_bgr=image_bgr,
            template_mask=template_mask,
            corners=corners,
            match_threshold=args.match_threshold,
            ring_density_min=args.ring_density,
            min_ecc_score=args.min_ecc,
            max_objects=args.max_objects,
            fan_center_x=fan_center_x,
            fan_center_y=fan_center_y,
            fan_diameter=fan_diameter,
        )

        effect, saved = render_thin_result(
            image_bgr=image_bgr,
            candidates=final,
            template_mask=template_mask,
            image_mask=image_mask,
            frame_index=frame_index,
        )

        input_path = output_dir / f"input_{name}.jpg"
        effect_path = output_dir / f"effect_{name}.jpg"
        ref.write_image(input_path, image_bgr)
        ref.write_image(effect_path, effect)
        effect_images.append(effect)

        result = {
            "name": name,
            "frame": frame_index,
            "input_image": str(input_path),
            "effect_image": str(effect_path),
            "debug": debug,
            "selected": saved,
        }
        all_results.append(result)
        print(
            f"[{name}] Hough={debug['hough_regions'].__len__()} "
            f"模板候选={debug['template_match_candidates']} "
            f"ECC通过={debug['ecc_accepted']} "
            f"最终={debug['final_objects']}",
            flush=True,
        )

    summary = {
        "template": str(template_path),
        "corner": str(corner_path),
        "parameters": {
            "match_threshold": args.match_threshold,
            "ring_density": args.ring_density,
            "min_ecc": args.min_ecc,
            "max_objects": args.max_objects,
            "scale_factors": list(SCALE_FACTORS),
            "angle_step_deg": ANGLE_STEP_DEG,
        },
        "results": all_results,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if len(effect_images) > 1:
        make_contact_sheet(effect_images, output_dir / "contact_sheet.jpg")

    print(f"结果目录：{output_dir}")
    print(f"汇总文件：{summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
