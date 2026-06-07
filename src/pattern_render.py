"""拼豆图纸渲染模块。"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render_color_pattern(
    pattern_array: np.ndarray,
    cell_size: int = 20,
    show_grid: bool = True,
    show_index: bool = True,
    board_size: tuple[int, int] | None = None,
    start_row: int = 0,
    start_col: int = 0,
    mask_array: np.ndarray | None = None,
) -> Image.Image:
    """将拼豆数组渲染为彩色图纸，适合打印和照图拼。"""
    pattern_array = _validate_pattern_array(pattern_array)
    height, width, _ = pattern_array.shape
    margin = _get_margin(cell_size, show_index)
    image = Image.new("RGB", (width * cell_size + margin, height * cell_size + margin), "white")

    pattern_image = Image.fromarray(pattern_array, mode="RGB").resize(
        (width * cell_size, height * cell_size),
        Image.Resampling.NEAREST,
    )
    image.paste(pattern_image, (margin, margin))

    draw = ImageDraw.Draw(image)
    mask_array = _validate_mask(mask_array, height, width)
    if mask_array is not None:
        _draw_blank_cells(draw, mask_array, cell_size, margin)
    font = _load_font(max(10, min(16, cell_size // 2)))
    if show_grid:
        _draw_grid(draw, width, height, cell_size, margin)
    if show_grid and board_size:
        _draw_board_boundaries(draw, width, height, cell_size, margin, board_size, start_row, start_col)
    if show_index:
        _draw_indexes(draw, width, height, cell_size, margin, font, start_row, start_col)

    return image


def render_symbol_pattern(
    pattern_array: np.ndarray,
    bead_color_table: list[dict[str, Any]],
    cell_size: int = 24,
    show_grid: bool = True,
    show_index: bool = True,
    board_size: tuple[int, int] | None = None,
    start_row: int = 0,
    start_col: int = 0,
    mask_array: np.ndarray | None = None,
) -> Image.Image:
    """生成每格带色号的编号图纸。"""
    pattern_array = _validate_pattern_array(pattern_array)
    height, width, _ = pattern_array.shape
    margin = _get_margin(cell_size, show_index)
    mask_array = _validate_mask(mask_array, height, width)
    image = render_color_pattern(pattern_array, cell_size, show_grid=False, show_index=False, mask_array=mask_array)
    if margin:
        canvas = Image.new("RGB", (width * cell_size + margin, height * cell_size + margin), "white")
        canvas.paste(image, (margin, margin))
        image = canvas

    draw = ImageDraw.Draw(image)
    font = _load_font(max(9, min(14, cell_size // 2)))
    rgb_to_label = {
        tuple(int(value) for value in row["rgb"]): _short_label(str(row["bead_id"]))
        for row in bead_color_table
    }

    for y in range(height):
        for x in range(width):
            if mask_array is not None and not mask_array[y, x]:
                continue
            rgb = tuple(int(value) for value in pattern_array[y, x])
            label = rgb_to_label.get(rgb, "")
            if not label:
                continue
            left = margin + x * cell_size
            top = margin + y * cell_size
            text_color = "white" if _is_dark_color(rgb) else "black"
            _draw_centered_text(draw, (left, top, left + cell_size, top + cell_size), label, font, text_color)

    if show_grid:
        _draw_grid(draw, width, height, cell_size, margin)
    if show_grid and board_size:
        _draw_board_boundaries(draw, width, height, cell_size, margin, board_size, start_row, start_col)
    if show_index:
        _draw_indexes(draw, width, height, cell_size, margin, font, start_row, start_col)

    return image


def render_legend(bead_color_table: list[dict[str, Any]]) -> Image.Image:
    """生成包含颜色块、编号、RGB 和数量的颜色图例。"""
    row_height = 34
    width = 500
    height = max(row_height * (len(bead_color_table) + 1) + 20, 80)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = _load_font(14)
    header_font = _load_font(15)

    draw.text((12, 10), "颜色块", fill="black", font=header_font)
    draw.text((90, 10), "编号", fill="black", font=header_font)
    draw.text((170, 10), "RGB", fill="black", font=header_font)
    draw.text((360, 10), "数量", fill="black", font=header_font)

    for index, row in enumerate(bead_color_table, start=1):
        y = 10 + index * row_height
        rgb = tuple(int(value) for value in row["rgb"])
        draw.rectangle((12, y + 4, 52, y + 26), fill=rgb, outline=(80, 80, 80))
        draw.text((90, y + 7), str(row["bead_id"]), fill="black", font=font)
        draw.text((170, y + 7), str(rgb), fill="black", font=font)
        draw.text((360, y + 7), str(row["count"]), fill="black", font=font)

    return image


def render_color_pattern_region(
    pattern_array: np.ndarray,
    row_start: int,
    row_end: int,
    col_start: int,
    col_end: int,
    cell_size: int = 20,
    show_grid: bool = True,
    show_index: bool = True,
    board_size: tuple[int, int] | None = None,
    mask_array: np.ndarray | None = None,
) -> Image.Image:
    """渲染图纸的指定行列区域，行列起点用于显示全局编号。"""
    region = _validate_pattern_array(pattern_array)[row_start:row_end, col_start:col_end]
    mask_region = None if mask_array is None else np.asarray(mask_array, dtype=bool)[row_start:row_end, col_start:col_end]
    return render_color_pattern(
        region,
        cell_size=cell_size,
        show_grid=show_grid,
        show_index=show_index,
        board_size=board_size,
        start_row=row_start,
        start_col=col_start,
        mask_array=mask_region,
    )


def render_symbol_pattern_region(
    pattern_array: np.ndarray,
    bead_color_table: list[dict[str, Any]],
    row_start: int,
    row_end: int,
    col_start: int,
    col_end: int,
    cell_size: int = 24,
    show_grid: bool = True,
    show_index: bool = True,
    board_size: tuple[int, int] | None = None,
    mask_array: np.ndarray | None = None,
) -> Image.Image:
    """渲染指定区域的编号图纸，适合 PDF 按板块分页。"""
    region = _validate_pattern_array(pattern_array)[row_start:row_end, col_start:col_end]
    mask_region = None if mask_array is None else np.asarray(mask_array, dtype=bool)[row_start:row_end, col_start:col_end]
    return render_symbol_pattern(
        region,
        bead_color_table,
        cell_size=cell_size,
        show_grid=show_grid,
        show_index=show_index,
        board_size=board_size,
        start_row=row_start,
        start_col=col_start,
        mask_array=mask_region,
    )


def render_preview_image(grid_image: Image.Image, cell_size: int = 16) -> Image.Image:
    """把低分辨率格图放大成适合页面查看的拼豆预览图。"""
    width, height = grid_image.size
    preview_size = (width * cell_size, height * cell_size)

    # 使用 NEAREST 保留清晰的像素格效果。
    return grid_image.resize(preview_size, Image.Resampling.NEAREST)


def _validate_pattern_array(pattern_array: np.ndarray) -> np.ndarray:
    """校验并规范化拼豆数组。"""
    array = np.asarray(pattern_array, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("pattern_array 必须是 height x width x 3 的 RGB 数组。")
    return array


def _validate_mask(mask_array: np.ndarray | None, height: int, width: int) -> np.ndarray | None:
    """校验可选主体 mask。"""
    if mask_array is None:
        return None
    mask = np.asarray(mask_array, dtype=bool)
    if mask.shape != (height, width):
        raise ValueError("mask_array 尺寸必须与 pattern_array 一致。")
    return mask


def _draw_blank_cells(
    draw: ImageDraw.ImageDraw,
    mask_array: np.ndarray,
    cell_size: int,
    margin: int,
) -> None:
    """把背景空格渲染为白底浅斜线。"""
    height, width = mask_array.shape
    for y in range(height):
        for x in range(width):
            if mask_array[y, x]:
                continue
            left = margin + x * cell_size
            top = margin + y * cell_size
            right = left + cell_size
            bottom = top + cell_size
            draw.rectangle((left, top, right, bottom), fill=(255, 255, 255))
            draw.line((left, bottom, right, top), fill=(225, 225, 225), width=1)


def _load_font(size: int) -> ImageFont.ImageFont:
    """加载系统字体；找不到中文字体时回退到 Pillow 默认字体。"""
    font_paths = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    ]
    for path in font_paths:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _get_margin(cell_size: int, show_index: bool) -> int:
    """根据是否显示行列编号计算边距。"""
    return max(34, cell_size + 12) if show_index else 0


def _draw_grid(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    cell_size: int,
    margin: int,
) -> None:
    """绘制普通网格线，并每 5/10 格加粗方便查数。"""
    end_x = margin + width * cell_size
    end_y = margin + height * cell_size

    for x in range(width + 1):
        line_x = margin + x * cell_size
        line_width = 3 if x % 10 == 0 else 2 if x % 5 == 0 else 1
        color = (45, 45, 45) if x % 10 == 0 else (90, 90, 90) if x % 5 == 0 else (180, 180, 180)
        draw.line((line_x, margin, line_x, end_y), fill=color, width=line_width)

    for y in range(height + 1):
        line_y = margin + y * cell_size
        line_width = 3 if y % 10 == 0 else 2 if y % 5 == 0 else 1
        color = (45, 45, 45) if y % 10 == 0 else (90, 90, 90) if y % 5 == 0 else (180, 180, 180)
        draw.line((margin, line_y, end_x, line_y), fill=color, width=line_width)


def _draw_indexes(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    cell_size: int,
    margin: int,
    font: ImageFont.ImageFont,
    start_row: int = 0,
    start_col: int = 0,
) -> None:
    """绘制从 1 开始的行列编号。"""
    for x in range(width):
        label = str(start_col + x + 1)
        box = (margin + x * cell_size, 0, margin + (x + 1) * cell_size, margin)
        _draw_centered_text(draw, box, label, font, "black")

    for y in range(height):
        label = str(start_row + y + 1)
        box = (0, margin + y * cell_size, margin, margin + (y + 1) * cell_size)
        _draw_centered_text(draw, box, label, font, "black")


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: str,
) -> None:
    """在指定矩形中居中绘制文本。"""
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = box[0] + (box[2] - box[0] - text_width) / 2
    y = box[1] + (box[3] - box[1] - text_height) / 2 - 1
    draw.text((x, y), text, fill=fill, font=font)


def _is_dark_color(rgb: tuple[int, int, int]) -> bool:
    """根据亮度判断背景是否偏深。"""
    red, green, blue = rgb
    return red * 0.299 + green * 0.587 + blue * 0.114 < 140


def _short_label(bead_id: str) -> str:
    """返回用于格子内显示的色号。"""
    return bead_id


def _draw_board_boundaries(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    cell_size: int,
    margin: int,
    board_size: tuple[int, int],
    start_row: int,
    start_col: int,
) -> None:
    """绘制拼豆板边界线。"""
    board_width, board_height = board_size
    if board_width <= 0 or board_height <= 0:
        return

    end_x = margin + width * cell_size
    end_y = margin + height * cell_size
    color = (220, 30, 30)

    for local_col in range(width + 1):
        global_col = start_col + local_col
        if global_col > 0 and global_col % board_width == 0:
            x = margin + local_col * cell_size
            draw.line((x, margin, x, end_y), fill=color, width=4)

    for local_row in range(height + 1):
        global_row = start_row + local_row
        if global_row > 0 and global_row % board_height == 0:
            y = margin + local_row * cell_size
            draw.line((margin, y, end_x, y), fill=color, width=4)
