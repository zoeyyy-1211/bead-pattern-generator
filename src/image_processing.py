"""图片读取、尺寸处理与拼豆图纸生成模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.color_quantization import quantize_image_to_pattern


def load_image(image_source: str | Path | Image.Image | Any) -> Image.Image:
    """读取 image_path、上传文件或 PIL Image，并统一转换为 RGB。"""
    try:
        if isinstance(image_source, Image.Image):
            image = image_source.copy()
        else:
            image = Image.open(image_source)
    except Exception as exc:
        raise ValueError("图片读取失败，请确认路径或上传文件有效。") from exc

    # 透明 PNG 先铺白底，避免透明区域在 RGB 转换时变黑。
    if image.mode in ("RGBA", "LA"):
        background = Image.new("RGB", image.size, "white")
        alpha = image.getchannel("A")
        background.paste(image.convert("RGBA"), mask=alpha)
        return background

    return image.convert("RGB")


def load_uploaded_image(uploaded_file: Any) -> Image.Image:
    """兼容旧调用：读取用户上传的图片，并统一转换为 RGB。"""
    return load_image(uploaded_file)


def calculate_target_height(
    image: Image.Image,
    target_width: int,
    target_height: int | None = None,
) -> int:
    """根据原图比例计算目标高度；用户传入高度时直接校验并返回。"""
    if target_width < 1:
        raise ValueError("target_width 必须大于 0。")
    if target_height is not None:
        if target_height < 1:
            raise ValueError("target_height 必须大于 0。")
        return target_height

    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("图片尺寸无效。")

    return max(1, round(target_width * height / width))


def resize_to_grid(
    image: Image.Image,
    target_width: int | None = None,
    target_height: int | None = None,
    grid_width: int | None = None,
) -> Image.Image:
    """将图片缩放为拼豆格尺寸，每个像素代表一个拼豆格子。"""
    width = target_width if target_width is not None else grid_width
    if width is None:
        raise ValueError("必须传入 target_width。")

    rgb_image = load_image(image)
    height = calculate_target_height(rgb_image, width, target_height)

    # LANCZOS 适合缩小图片，缩完后的每个像素就是一个拼豆格子。
    return rgb_image.resize((width, height), Image.Resampling.LANCZOS)


def generate_bead_pattern(
    image_source: str | Path | Image.Image | Any,
    target_width: int,
    target_height: int | None = None,
    max_colors: int = 16,
    use_dithering: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray | None]:
    """生成拼豆图纸核心数据：pattern_array、color_table 和可选 mask_array。"""
    image = load_image(image_source)
    grid_image = resize_to_grid(
        image,
        target_width=target_width,
        target_height=target_height,
    )
    pattern_array, color_table = quantize_image_to_pattern(
        grid_image,
        max_colors=max_colors,
        use_dithering=use_dithering,
    )
    return pattern_array, color_table, None


def generate_bead_pattern_with_mask(
    image_source: str | Path | Image.Image | Any,
    target_width: int,
    target_height: int | None = None,
    max_colors: int = 16,
    use_dithering: bool = False,
    remove_background: bool = False,
    background_tolerance: int = 35,
    preserve_edge_detail: bool = True,
) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray | None]:
    """生成拼豆图纸；开启背景去除时额外返回主体 mask。"""
    image = load_image(image_source)
    grid_image = resize_to_grid(image, target_width=target_width, target_height=target_height)
    mask_array = None
    if remove_background:
        original_mask = extract_subject_mask(
            image,
            tolerance=background_tolerance,
            preserve_edge_detail=preserve_edge_detail,
        )
        mask_image = Image.fromarray((original_mask * 255).astype(np.uint8), mode="L")
        mask_array = np.asarray(mask_image.resize(grid_image.size, Image.Resampling.NEAREST), dtype=np.uint8) > 0

    pattern_array, color_table = quantize_image_to_pattern(
        grid_image,
        max_colors=max_colors,
        use_dithering=use_dithering,
        mask_array=mask_array,
    )
    return pattern_array, color_table, mask_array


def extract_subject_mask(
    image: Image.Image,
    tolerance: int = 35,
    preserve_edge_detail: bool = True,
) -> np.ndarray:
    """根据边缘背景色自动提取主体区域，True 表示需要拼。"""
    rgb_image = image.convert("RGB")
    array = np.asarray(rgb_image, dtype=np.uint8)
    height, width, _ = array.shape
    edge = max(2, min(width, height) // 30)
    edge_pixels = np.concatenate(
        [
            array[:edge, :, :].reshape(-1, 3),
            array[-edge:, :, :].reshape(-1, 3),
            array[:, :edge, :].reshape(-1, 3),
            array[:, -edge:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    background_rgb = np.median(edge_pixels, axis=0)
    distances = np.linalg.norm(array.astype(np.float32) - background_rgb.astype(np.float32), axis=2)
    background_candidate = distances <= float(tolerance)
    background = _edge_connected_background(background_candidate)
    subject = ~background
    if preserve_edge_detail:
        subject = _dilate_mask(subject)
    return subject


def _edge_connected_background(background_candidate: np.ndarray) -> np.ndarray:
    """只保留与图片边缘连通的背景，避免误删主体内部浅色区域。"""
    height, width = background_candidate.shape
    visited = np.zeros_like(background_candidate, dtype=bool)
    stack: list[tuple[int, int]] = []

    for x in range(width):
        if background_candidate[0, x]:
            stack.append((0, x))
        if background_candidate[height - 1, x]:
            stack.append((height - 1, x))
    for y in range(height):
        if background_candidate[y, 0]:
            stack.append((y, 0))
        if background_candidate[y, width - 1]:
            stack.append((y, width - 1))

    while stack:
        y, x = stack.pop()
        if visited[y, x] or not background_candidate[y, x]:
            continue
        visited[y, x] = True
        for next_y, next_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= next_y < height and 0 <= next_x < width and not visited[next_y, next_x]:
                stack.append((next_y, next_x))

    return visited


def _dilate_mask(mask: np.ndarray) -> np.ndarray:
    """轻微扩大主体区域，减少边缘细节被误删。"""
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    result = mask.copy()
    for y_offset in range(3):
        for x_offset in range(3):
            result |= padded[y_offset : y_offset + mask.shape[0], x_offset : x_offset + mask.shape[1]]
    return result
