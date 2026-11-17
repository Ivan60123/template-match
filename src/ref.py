from __future__ import annotations
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
import cv2
import numpy as np
MIN_CANDIDATE_MEAN_V = 20.0

@dataclass
class Candidate:
    x: int
    y: int
    width: int
    height: int
    scale: float    #缩放倍数
    angle: float
    match_score: float
    ecc_score: float | None = None
    corners: list[list[float]] | None = None
    center: list[float] | None = None
    inside_image: bool = False  #四角点是否在图像内部
    status: str = "review"  
    overlay_lines: list[list[list[float]]] | None = None    #变换后的线条用于可视化


def log(message: str) -> None:
    print(message, flush=True)

#处理传入路径
def resolve_path(path_text: str | None, script_dir: Path, default_name: str) -> Path:
    if path_text is None:
        return script_dir / default_name
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()

#读取图片，对中文路径或特殊字符路径更稳妥
def read_image(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"找不到图片：{path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片：{path}")
    return image

#保存图片
def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix or ".jpg"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError(f"无法编码输出图片：{path}")
    encoded.tofile(str(path))

#转换为单通道
def brightness_image(image: np.ndarray, channel: str) -> np.ndarray:
    """把彩色图变成单通道图，供匹配和 ECC 使用。"""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if channel == "gray":
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if channel == "v":
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        return hsv[:, :, 2]
    raise ValueError(f"未知亮度通道：{channel}")

#解析参数中的尺度scale列表并排好序返回成为列表
def parse_scales(text: str) -> list[float]:
    scales: list[float] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        value = float(part)
        if value <= 0:
            raise ValueError("模板尺度必须大于 0")
        scales.append(value)
    if not scales:
        raise ValueError("至少需要一个模板尺度")
    return sorted(set(scales))

#同理解析angles
def parse_angles(text: str) -> list[float]:
    angles: list[float] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        angles.append(float(part))
    if not angles:
        raise ValueError("至少需要一个模板旋转角度")
    return sorted(set(angles))

#解析四个角点的JSON文件
def parse_corners_file(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = payload.get("corners") if isinstance(payload, dict) else payload
    if raw is None:
        raise ValueError("corners.json 中缺少 corners 字段")
    corners = np.asarray(raw, dtype=np.float32)
    if corners.shape != (4, 2):
        raise ValueError(f"corners 必须是 4x2 数组，当前形状为 {corners.shape}")
    return corners


#旋转模板并返回旋转后的模板和旋转矩阵
def rotate_template(
    template_gray: np.ndarray,
    angle_degrees: float,
) -> tuple[np.ndarray, np.ndarray]:

    h, w = template_gray.shape
    center = (w*0.5,h*0.5)
    #获取旋转矩阵，围绕center旋转angle_degrees度，缩放倍数1.0
    matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)

    cos_value = abs(matrix[0, 0])
    sin_value = abs(matrix[0, 1])
    new_w = max(1, int(math.ceil(h * sin_value + w * cos_value)))
    new_h = max(1, int(math.ceil(h * cos_value + w * sin_value)))
    matrix[0, 2] += new_w * 0.5 - center[0]
    matrix[1, 2] += new_h * 0.5 - center[1]

    rotated = cv2.warpAffine(
        template_gray,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return rotated, matrix.astype(np.float32)

#计算矩形的交并比
def box_iou(a: Candidate, b: Candidate) -> float:
    ax1, ay1 = a.x, a.y
    ax2, ay2 = a.x + a.width, a.y + a.height
    bx1, by1 = b.x, b.y
    bx2, by2 = b.x + b.width, b.y + b.height

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    intersection = float(iw * ih)
    area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
    area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0

#计算两个任意形状的四边形的交并比
def polygon_iou(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    pa = np.asarray(a, dtype=np.float32).reshape(-1, 1, 2)
    pb = np.asarray(b, dtype=np.float32).reshape(-1, 1, 2)
    area_a = abs(float(cv2.contourArea(pa)))
    area_b = abs(float(cv2.contourArea(pb)))
    if area_a <= 0 or area_b <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(pa, pb)
    union = area_a + area_b - float(intersection)
    return float(intersection) / union if union > 0 else 0.0

#去除重复候选，保证同一个位置只有一个候选框
def nms_candidates(candidates: Iterable[Candidate], threshold: float) -> list[Candidate]:
    ordered = sorted(candidates, key=lambda item: item.match_score, reverse=True)
    kept: list[Candidate] = []
    for candidate in ordered:
        if all(box_iou(candidate, other) <= threshold for other in kept):
            kept.append(candidate)
    return kept

#模板匹配
def find_match_candidates(
    image_gray: np.ndarray,
    template_gray: np.ndarray,
    scales: Sequence[float],
    angles: Sequence[float],
    match_threshold: float,
    max_per_scale: int,
) -> list[Candidate]:
    
    image_h, image_w = image_gray.shape
    template_h, template_w = template_gray.shape
    candidates: list[Candidate] = []
    integral = cv2.integral(image_gray, sdepth=cv2.CV_64F)

#主要流程：遍历每个角度然后遍历每个缩放尺度进行匹配，计算相似度

    for angle in angles:
        rotated_template, _ = rotate_template(template_gray, angle)
        rotated_h, rotated_w = rotated_template.shape

        for scale in scales:
            resized_w = int(round(rotated_w * scale))
            resized_h = int(round(rotated_h * scale))
            if resized_w < 8 or resized_h < 8:
                continue
            if resized_w > image_w or resized_h > image_h:
                continue

            interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            resized = cv2.resize(
                rotated_template,
                (resized_w, resized_h),
                interpolation=interpolation,
            )
            response = cv2.matchTemplate(image_gray, resized, cv2.TM_CCOEFF_NORMED)

            # 找局部峰值，避免只保留全图唯一的最大值。
            kernel_size = max(3, min(resized_w, resized_h) // 3)
            if kernel_size % 2 == 0:
                kernel_size += 1
            kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
            dilated = cv2.dilate(response, kernel)
            peak_mask = (response >= match_threshold) & (response >= dilated - 1e-7)
            ys, xs = np.where(peak_mask)
            if ys.size == 0:
                continue

            # 先向量化过滤低亮度区域，再只为当前尺度的前若干个峰创建 Candidate。
            sums = (
                integral[ys + resized_h, xs + resized_w]
                - integral[ys, xs + resized_w]
                - integral[ys + resized_h, xs]
                + integral[ys, xs]
            )
            means = sums / float(resized_w * resized_h)
            valid = means >= MIN_CANDIDATE_MEAN_V
            ys = ys[valid]
            xs = xs[valid]
            if ys.size == 0:
                continue

            values = response[ys, xs]
            if ys.size > max_per_scale:
                keep = np.argpartition(values, -max_per_scale)[-max_per_scale:]
                ys = ys[keep]
                xs = xs[keep]
                values = values[keep]

            for y, x in zip(ys.tolist(), xs.tolist()):
                candidates.append(
                    Candidate(
                        x=int(x),
                        y=int(y),
                        width=resized_w,
                        height=resized_h,
                        scale=float(scale),
                        angle=float(angle),
                        match_score=float(response[y, x]),
                    )
                )

    return nms_candidates(candidates, threshold=0.35)


def ecc_warp(
    template_gray: np.ndarray,
    roi_gray: np.ndarray,
    motion_type: str,
    max_iterations: int,
    epsilon: float,
    gauss_filter_size: int,
) -> tuple[float, np.ndarray] | None:

    motion_map = {
        "translation": cv2.MOTION_TRANSLATION,
        "euclidean": cv2.MOTION_EUCLIDEAN,
        "affine": cv2.MOTION_AFFINE,
        "homography": cv2.MOTION_HOMOGRAPHY,
    }
    motion = motion_map[motion_type]
    if motion == cv2.MOTION_HOMOGRAPHY:
        warp = np.eye(3, 3, dtype=np.float32)
    else:
        warp = np.eye(2, 3, dtype=np.float32)

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        int(max_iterations),
        float(epsilon),
    )
    try:
        score, warp = cv2.findTransformECC(
            template_gray,
            roi_gray,
            warp,
            motion,
            criteria,
            None,
            int(gauss_filter_size),
        )
        return float(score), warp
    except cv2.error:
        return None

#变换模板四个角点
def transform_points(points: np.ndarray, warp: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if warp.shape == (2, 3):
        result = cv2.transform(points.reshape(1, -1, 2), warp)
    elif warp.shape == (3, 3):
        result = cv2.perspectiveTransform(points.reshape(-1, 1, 2), warp)
    else:
        raise ValueError(f"不支持的变换矩阵形状：{warp.shape}")
    return result.reshape(-1, 2)

#提取模板轮廓用于画图，Canny边缘检测
def template_overlay_lines(
    template_image: np.ndarray,
    warp: np.ndarray,
    offset_x: float,
    offset_y: float,
) -> list[list[list[float]]]:
    if template_image.size == 0:
        return []
    edges = cv2.Canny(template_image, 30, 100)
    edges = cv2.dilate(edges, np.ones((2, 2), dtype=np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    min_area = max(2.0, template_image.shape[0] * template_image.shape[1] * 0.0002)
    lines: list[list[list[float]]] = []
    for contour in contours:
        if abs(float(cv2.contourArea(contour))) < min_area:
            continue
        points = contour.reshape(-1, 2).astype(np.float32)
        if len(points) < 3:
            continue
        points = transform_points(points, warp)
        points[:, 0] += offset_x
        points[:, 1] += offset_y
        lines.append(points.round(4).tolist())
    return lines

#对模板匹配得到的区域进行ECC精修
def refine_candidate(
    image_gray: np.ndarray,
    template_gray: np.ndarray,
    template_corners: np.ndarray,
    candidate: Candidate,
    motion_type: str,   #ECC用的变化类型
    max_iterations: int,    #最多迭代多少次
    epsilon: float, #收敛域值
    gauss_filter_size: int,
    min_ecc_score: float,   #可接受阈值
) -> Candidate:
    
    image_h, image_w = image_gray.shape
    x, y = candidate.x, candidate.y
    w, h = candidate.width, candidate.height
    roi = image_gray[y : y + h, x : x + w]
    if roi.shape != (h, w):
        return candidate

    rotated_template, rotation_matrix = rotate_template(template_gray, candidate.angle)
    rotated_h, rotated_w = rotated_template.shape

    # 原始模板角点先旋转到旋转模板坐标，再缩放到当前候选大小。
    rotated_corners = transform_points(template_corners, rotation_matrix)
    scale_y = h / float(rotated_h)
    scale_x = w / float(rotated_w)
    scaled_corners = rotated_corners.copy()
    scaled_corners[:, 0] *= scale_x
    scaled_corners[:, 1] *= scale_y

    resized_rotated_template = cv2.resize(rotated_template, (w, h))
    refine = ecc_warp(
        template_gray=resized_rotated_template,
        roi_gray=roi,
        motion_type=motion_type,
        max_iterations=max_iterations,
        epsilon=epsilon,
        gauss_filter_size=gauss_filter_size,
    )

    if refine is None:
        # ECC 失败时仍保留 matchTemplate 结果，方便人工检查。
        warp = np.eye(2, 3, dtype=np.float32)
        corners = scaled_corners + np.array([x, y], dtype=np.float32)
        candidate.corners = corners.round(4).tolist()
        candidate.ecc_score = None
        candidate.status = "review_ecc_failed"
    else:
        ecc_score, warp = refine
        # OpenCV 的 ECC 矩阵方向是：模板坐标 -> 输入图/ROI 坐标。
        corners_roi = transform_points(scaled_corners, warp)
        corners = corners_roi + np.array([x, y], dtype=np.float32)
        candidate.corners = corners.round(4).tolist()
        candidate.ecc_score = ecc_score
        candidate.status = "accepted" if ecc_score >= min_ecc_score else "review_low_ecc"

    candidate.overlay_lines = template_overlay_lines(
        resized_rotated_template,
        warp,
        float(x),
        float(y),
    )

    candidate.center = np.mean(np.asarray(candidate.corners), axis=0).round(4).tolist()
    candidate.inside_image = bool(
        np.all(np.asarray(candidate.corners)[:, 0] >= 0)
        and np.all(np.asarray(candidate.corners)[:, 0] < image_w)
        and np.all(np.asarray(candidate.corners)[:, 1] >= 0)
        and np.all(np.asarray(candidate.corners)[:, 1] < image_h)
    )
    if not candidate.inside_image and candidate.status == "accepted":
        candidate.status = "review_outside_image"
    return candidate

#批量精修并保留质量高且不重复的目标
def refine_and_deduplicate(
    candidates: Sequence[Candidate],
    image_gray: np.ndarray,
    template_gray: np.ndarray,
    template_corners: np.ndarray,
    motion_type: str,
    max_iterations: int,
    epsilon: float,
    gauss_filter_size: int,
    min_ecc_score: float,
    max_objects: int,
) -> list[Candidate]:
    
    refined = [
        refine_candidate(
            image_gray=image_gray,
            template_gray=template_gray,
            template_corners=template_corners,
            candidate=candidate,
            motion_type=motion_type,
            max_iterations=max_iterations,
            epsilon=epsilon,
            gauss_filter_size=gauss_filter_size,
            min_ecc_score=min_ecc_score,
        )
        for candidate in candidates
    ]

    refined.sort(
        key=lambda item: (
            item.ecc_score if item.ecc_score is not None else -1.0,
            item.match_score,
        ),
        reverse=True,
    )

    kept: list[Candidate] = []
    for candidate in refined:
        # 非 accepted 候选一律视为非目标，直接丢弃。
        if candidate.status != "accepted":
            continue
        if candidate.corners is None:
            continue
        #批量去重，交并比大于0.35认为是同一个目标
        if any(
            polygon_iou(candidate.corners, other.corners) > 0.35
            for other in kept
            if other.corners is not None
        ):
            continue
        kept.append(candidate)
        if len(kept) >= max_objects:
            break
    return kept

#绘制轮廓
def draw_annotations(
    image: np.ndarray,
    objects: Sequence[Candidate],
) -> np.ndarray:
    output = image.copy()
    colors = [(0, 255, 0), (0, 200, 255), (255, 160, 0), (255, 0, 255), (0, 255, 255)]
    for index, item in enumerate(objects):
        if item.corners is None:
            continue
        points = np.asarray(item.corners, dtype=np.float32).round().astype(np.int32)
        color = colors[index % len(colors)]

        # 绿色线：把模板中的圆环、灯带等有效轮廓变换到原图。
        for line in item.overlay_lines or []:
            line_points = np.asarray(line, dtype=np.float32).round().astype(np.int32)
            if len(line_points) >= 2:
                cv2.polylines(
                    output,
                    [line_points.reshape(-1, 1, 2)],
                    True,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

        for point_index, point in enumerate(points):
            cv2.circle(output, tuple(point.tolist()), 5, color, -1, cv2.LINE_AA)
            cv2.putText(
                output,
                f"p{point_index}",
                (int(point[0]) + 5, int(point[1]) - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    return output
