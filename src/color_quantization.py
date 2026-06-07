"""颜色聚类与颜色统计模块。"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from PIL import Image

# macOS 受限环境可能无法读取物理核心数，给 joblib 一个稳定默认值。
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from sklearn.cluster import MiniBatchKMeans


def quantize_image_to_pattern(
    image: Image.Image,
    max_colors: int,
    use_dithering: bool = False,
    mask_array: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """用 MiniBatchKMeans 将图片压缩为拼豆颜色数组和颜色统计表。"""
    if max_colors < 1:
        raise ValueError("max_colors 必须大于 0。")

    try:
        rgb_image = image.convert("RGB")
        image_array = np.asarray(rgb_image, dtype=np.uint8)
    except Exception as exc:
        raise ValueError("无法读取图片像素，请确认输入是有效图片。") from exc

    height, width, _ = image_array.shape
    if mask_array is not None:
        mask_array = np.asarray(mask_array, dtype=bool)
        if mask_array.shape != (height, width):
            raise ValueError("mask_array 尺寸必须与图片尺寸一致。")
        active_pixels = image_array[mask_array]
        if active_pixels.size == 0:
            raise ValueError("主体提取后没有可用像素，请调低背景容差或关闭自动去除背景。")
        pixels = active_pixels.reshape(-1, 3)
    else:
        pixels = image_array.reshape(-1, 3)
    unique_colors = np.unique(pixels, axis=0)
    color_count = min(max_colors, len(unique_colors))

    if color_count <= 0:
        raise ValueError("图片没有可用像素。")

    # 原图颜色数没有超过限制时，直接使用原色，避免小图聚类报错或颜色漂移。
    if len(unique_colors) <= max_colors:
        pattern_array = image_array.copy()
    else:
        palette = _fit_palette_with_kmeans(pixels, color_count)
        if use_dithering:
            pattern_array = _apply_floyd_steinberg_dithering(image_array, palette)
        else:
            pattern_array = image_array.copy()
            target_pixels = image_array[mask_array] if mask_array is not None else image_array.reshape(-1, 3)
            labels = _nearest_palette_indices(target_pixels.astype(np.float32), palette)
            mapped = palette[labels].astype(np.uint8)
            if mask_array is not None:
                pattern_array[mask_array] = mapped
            else:
                pattern_array = mapped.reshape(height, width, 3)

    color_table = build_color_table(pattern_array, mask_array=mask_array)
    return pattern_array, color_table


def build_color_table(pattern_array: np.ndarray, mask_array: np.ndarray | None = None) -> list[dict[str, Any]]:
    """根据拼豆颜色数组生成颜色编号、RGB、数量和占比。"""
    if pattern_array.ndim != 3 or pattern_array.shape[2] != 3:
        raise ValueError("pattern_array 必须是 height x width x 3 的 RGB 数组。")

    pixels = pattern_array[mask_array] if mask_array is not None else pattern_array.reshape(-1, 3)
    colors, counts = np.unique(pixels, axis=0, return_counts=True)
    total = int(counts.sum())
    order = np.argsort(-counts)

    table: list[dict[str, Any]] = []
    for color_id, index in enumerate(order, start=1):
        rgb = tuple(int(value) for value in colors[index])
        count = int(counts[index])
        table.append(
            {
                "color_id": color_id,
                "rgb": rgb,
                "count": count,
                "percent": round(count / total * 100, 2) if total else 0.0,
            }
        )

    return table


def pattern_array_to_image(pattern_array: np.ndarray) -> Image.Image:
    """将 height x width x 3 的拼豆数组转换为 Pillow 图片。"""
    if pattern_array.ndim != 3 or pattern_array.shape[2] != 3:
        raise ValueError("pattern_array 必须是 height x width x 3 的 RGB 数组。")

    return Image.fromarray(pattern_array.astype(np.uint8), mode="RGB")


def reduce_colors(image: Image.Image, max_colors: int) -> Image.Image:
    """兼容旧调用：返回颜色压缩后的 RGB 图片。"""
    pattern_array, _ = quantize_image_to_pattern(image, max_colors=max_colors)
    return pattern_array_to_image(pattern_array)


def _fit_palette_with_kmeans(pixels: np.ndarray, color_count: int) -> np.ndarray:
    """使用 MiniBatchKMeans 聚类得到调色板。"""
    try:
        kmeans = MiniBatchKMeans(
            n_clusters=color_count,
            random_state=42,
            batch_size=max(1024, color_count * 128),
            n_init=3,
        )
        kmeans.fit(pixels.astype(np.float32))
    except Exception as exc:
        raise RuntimeError("颜色聚类失败，请尝试降低图片尺寸或颜色数量。") from exc

    return np.clip(np.rint(kmeans.cluster_centers_), 0, 255).astype(np.uint8)


def _nearest_palette_indices(pixels: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """为每个像素寻找最近的调色板颜色。"""
    palette_float = palette.astype(np.float32)
    distances = ((pixels[:, None, :] - palette_float[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(distances, axis=1)


def _apply_floyd_steinberg_dithering(
    image_array: np.ndarray,
    palette: np.ndarray,
) -> np.ndarray:
    """使用 Floyd-Steinberg 误差扩散抖动映射到调色板。"""
    work_array = image_array.astype(np.float32).copy()
    output = np.zeros_like(image_array, dtype=np.uint8)
    height, width, _ = work_array.shape

    for y in range(height):
        for x in range(width):
            old_pixel = work_array[y, x].copy()
            palette_index = _nearest_palette_indices(old_pixel.reshape(1, 3), palette)[0]
            new_pixel = palette[palette_index].astype(np.float32)
            output[y, x] = new_pixel.astype(np.uint8)
            error = old_pixel - new_pixel

            if x + 1 < width:
                work_array[y, x + 1] += error * 7 / 16
            if y + 1 < height:
                if x > 0:
                    work_array[y + 1, x - 1] += error * 3 / 16
                work_array[y + 1, x] += error * 5 / 16
                if x + 1 < width:
                    work_array[y + 1, x + 1] += error * 1 / 16

    return np.clip(output, 0, 255).astype(np.uint8)
