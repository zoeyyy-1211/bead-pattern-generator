"""导出工具模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import Workbook
from openpyxl.styles import Alignment, PatternFill
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas

from src.pattern_render import render_legend, render_symbol_pattern_region


def export_png(image: Image.Image, output_path: str | Path) -> Path:
    """保存 PNG 图片。"""
    try:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, format="PNG")
        return path
    except Exception as exc:
        raise RuntimeError(f"PNG 导出失败：{output_path}") from exc


def save_png(image: Image.Image, output_path: str | Path) -> Path:
    """兼容旧调用：保存 PNG 图片。"""
    return export_png(image, output_path)


def export_excel(
    bead_color_table: list[dict[str, Any]],
    pattern_matrix: list[list[str]],
    output_path: str | Path,
) -> Path:
    """导出颜色统计和 bead_id 图纸矩阵到 Excel。"""
    try:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        workbook = Workbook()

        usage_sheet = workbook.active
        usage_sheet.title = "颜色用量统计"
        usage_sheet.append(["颜色编号", "中文名", "英文名", "RGB", "数量", "占比"])
        for row in bead_color_table:
            usage_sheet.append(
                [
                    row["bead_id"],
                    row["name_cn"],
                    row["name_en"],
                    str(row["rgb"]),
                    row["count"],
                    row["percent"],
                ]
            )

        matrix_sheet = workbook.create_sheet("图纸矩阵")
        id_to_rgb = {row["bead_id"]: row["rgb"] for row in bead_color_table}
        for row_index, matrix_row in enumerate(pattern_matrix, start=1):
            for col_index, bead_id in enumerate(matrix_row, start=1):
                cell = matrix_sheet.cell(row=row_index, column=col_index, value=bead_id)
                cell.alignment = Alignment(horizontal="center", vertical="center")
                rgb = id_to_rgb.get(bead_id)
                if rgb:
                    cell.fill = PatternFill(fill_type="solid", fgColor=_rgb_to_hex(rgb))

        for sheet in (usage_sheet, matrix_sheet):
            for column_cells in sheet.columns:
                column_letter = column_cells[0].column_letter
                sheet.column_dimensions[column_letter].width = 14

        workbook.save(path)
        return path
    except Exception as exc:
        raise RuntimeError(f"Excel 导出失败：{output_path}") from exc


def export_pdf(
    color_pattern_image: Image.Image,
    symbol_pattern_image: Image.Image,
    legend_image: Image.Image,
    output_path: str | Path,
    pattern_info: dict[str, Any] | None = None,
    pattern_array: Any | None = None,
    mask_array: Any | None = None,
    bead_color_table: list[dict[str, Any]] | None = None,
    board_size: tuple[int, int] | None = None,
    export_settings: dict[str, Any] | None = None,
) -> Path:
    """导出包含彩色图纸、编号图纸和颜色图例的 PDF。"""
    try:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        settings = export_settings or {}
        page_size = _page_size(settings.get("orientation", "自动"), color_pattern_image.size)
        pdf = canvas.Canvas(str(path), pagesize=page_size)
        page_width, page_height = page_size
        margin = 36
        font_name = _get_pdf_font()

        info = pattern_info or {}
        _draw_cover_page(pdf, info, page_width, page_height, margin, font_name)

        pdf.showPage()
        mode = settings.get("pdf_mode", "按板块分页")
        if mode == "整图缩放" or pattern_array is None or bead_color_table is None:
            _draw_image_page(pdf, color_pattern_image, "彩色图纸", page_width, page_height, margin, font_name)
            _draw_image_page(pdf, symbol_pattern_image, "编号图纸", page_width, page_height, margin, font_name)
        else:
            _draw_paginated_symbol_pages(
                pdf,
                pattern_array,
                mask_array,
                bead_color_table,
                board_size or (29, 29),
                settings,
                page_width,
                page_height,
                margin,
                font_name,
            )
        _draw_image_page(pdf, legend_image, "颜色图例", page_width, page_height, margin, font_name)
        pdf.save()
        return path
    except Exception as exc:
        raise RuntimeError(f"PDF 导出失败：{output_path}") from exc


def _draw_cover_page(
    pdf: canvas.Canvas,
    info: dict[str, Any],
    page_width: float,
    page_height: float,
    margin: float,
    font_name: str,
) -> None:
    """绘制 PDF 首页总览。"""
    pdf.setFont(font_name, 22)
    pdf.drawString(margin, page_height - margin - 10, "拼豆图纸")
    pdf.setFont(font_name, 12)
    y = page_height - margin - 50
    board = info.get("board_info", {}) or {}
    lines = [
        f"图纸尺寸：{info.get('width', '-')} x {info.get('height', '-')} 格",
        f"总颗数：{info.get('total_beads', '-')} 颗",
        f"主体颗数：{info.get('active_beads', info.get('total_beads', '-'))} 颗",
        f"空白格数：{info.get('blank_cells', 0)} 格",
        f"实际颜色数：{info.get('color_count', '-')} 色",
        f"可用色卡范围：{info.get('palette_label', '-')}",
        f"所需拼豆板：横向 {board.get('boards_x', '-')} 块，纵向 {board.get('boards_y', '-')} 块，共 {board.get('total_boards', '-')} 块",
        f"覆盖范围：{board.get('covered_width', '-')} x {board.get('covered_height', '-')} 格",
        f"边缘空余：右侧 {board.get('empty_right', '-')} 格，下方 {board.get('empty_bottom', '-')} 格",
        f"跳过空板块：{info.get('skipped_empty_boards', 0)} 块",
        f"导出时间：{info.get('export_time', '-')}",
    ]
    for line in lines:
        pdf.drawString(margin, y, line)
        y -= 22


def _draw_paginated_symbol_pages(
    pdf: canvas.Canvas,
    pattern_array: Any,
    mask_array: Any | None,
    bead_color_table: list[dict[str, Any]],
    board_size: tuple[int, int],
    settings: dict[str, Any],
    page_width: float,
    page_height: float,
    margin: float,
    font_name: str,
) -> None:
    """按板块或固定行列范围绘制编号分页。"""
    height, width = pattern_array.shape[:2]
    if settings.get("pdf_mode") == "按固定行列分页":
        page_cols = int(settings.get("fixed_cols") or board_size[0])
        page_rows = int(settings.get("fixed_rows") or board_size[1])
    else:
        page_cols, page_rows = board_size

    ranges = []
    for row_start in range(0, height, page_rows):
        for col_start in range(0, width, page_cols):
            row_end = min(row_start + page_rows, height)
            col_end = min(col_start + page_cols, width)
            if mask_array is not None and not mask_array[row_start:row_end, col_start:col_end].any():
                continue
            ranges.append((row_start, row_end, col_start, col_end))

    total_pages = len(ranges)
    for page_index, (row_start, row_end, col_start, col_end) in enumerate(ranges, start=1):
        board_row = row_start // page_rows + 1
        board_col = col_start // page_cols + 1
        title = f"板块 {page_index} / {total_pages}    第 {board_row} 行 / 第 {board_col} 列板块"
        range_text = f"图纸范围：行 {row_start + 1}-{row_end}，列 {col_start + 1}-{col_end}"
        image = render_symbol_pattern_region(
            pattern_array,
            bead_color_table,
            row_start,
            row_end,
            col_start,
            col_end,
            cell_size=24,
            show_grid=True,
            show_index=True,
            board_size=board_size,
            mask_array=mask_array,
        )
        pdf.setFont(font_name, 13)
        pdf.drawString(margin, page_height - margin, title)
        if settings.get("show_page_info", True):
            pdf.setFont(font_name, 10)
            pdf.drawString(margin, page_height - margin - 16, range_text)

        footer_height = 100 if settings.get("show_page_legend", True) else 20
        _draw_image_scaled(
            pdf,
            image,
            margin,
            margin + footer_height,
            page_width - margin * 2,
            page_height - margin * 2 - footer_height - 30,
        )

        if settings.get("show_page_legend", True):
            legend = render_legend(bead_color_table)
            _draw_image_scaled(pdf, legend, margin, margin + 18, page_width - margin * 2, 78)
        if settings.get("show_page_info", True):
            pdf.setFont(font_name, 9)
            pdf.drawCentredString(page_width / 2, margin / 2, f"第 {page_index} 页 / 共 {total_pages} 页")
        pdf.showPage()


def export_zip(files: list[str | Path], zip_path: str | Path) -> Path:
    """将多个导出文件打包成 zip。"""
    try:
        path = Path(zip_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(path, "w", ZIP_DEFLATED) as zip_file:
            for file_path in files:
                file = Path(file_path)
                if file.exists():
                    zip_file.write(file, arcname=file.name)
        return path
    except Exception as exc:
        raise RuntimeError(f"ZIP 导出失败：{zip_path}") from exc


def _draw_image_page(
    pdf: canvas.Canvas,
    image: Image.Image,
    title: str,
    page_width: float,
    page_height: float,
    margin: float,
    font_name: str,
) -> None:
    """将单张图片缩放到 PDF 页面内。"""
    pdf.setFont(font_name, 16)
    pdf.drawString(margin, page_height - margin, title)

    max_width = page_width - margin * 2
    max_height = page_height - margin * 2 - 28
    _draw_image_scaled(pdf, image, margin, margin, max_width, max_height)
    pdf.showPage()


def _draw_image_scaled(
    pdf: canvas.Canvas,
    image: Image.Image,
    x_min: float,
    y_min: float,
    max_width: float,
    max_height: float,
) -> None:
    """在给定区域内等比例绘制图片。"""
    image_width, image_height = image.size
    scale = min(max_width / image_width, max_height / image_height, 1)
    draw_width = image_width * scale
    draw_height = image_height * scale
    x = x_min + (max_width - draw_width) / 2
    y = y_min + (max_height - draw_height) / 2
    pdf.drawImage(ImageReader(image), x, y, width=draw_width, height=draw_height, preserveAspectRatio=True)


def _page_size(orientation: str, image_size: tuple[int, int]) -> tuple[float, float]:
    """根据导出设置选择 A4 方向。"""
    portrait = A4
    landscape = (A4[1], A4[0])
    if orientation == "纵向":
        return portrait
    if orientation == "横向":
        return landscape
    image_width, image_height = image_size
    return landscape if image_width > image_height else portrait


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    """将 RGB 转换为 openpyxl 使用的十六进制颜色。"""
    red, green, blue = (int(value) for value in rgb)
    return f"{red:02X}{green:02X}{blue:02X}"


def _get_pdf_font() -> str:
    """注册中文 PDF 字体；失败时回退到 Helvetica。"""
    try:
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        return "STSong-Light"
    except Exception:
        return "Helvetica"
