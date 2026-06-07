"""拼豆色卡匹配模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


REFERENCE_BEAD_IDS_221 = [
    "H2", "H1", "H18", "H12", "H19", "H13", "H17", "H9", "H8", "H10", "H21", "H22",
    "H11", "H14", "H3", "H15", "H4", "H5", "H6", "H16", "H7", "H20", "H23", "F12",
    "F2", "F3", "F13", "A14", "F4", "F5", "F15", "F8", "F7", "A11", "A18", "A5",
    "A13", "A6", "A9", "A10", "A7", "A2", "A1", "A16", "A15", "A3", "A17", "A4",
    "A8", "A20", "A21", "A22", "A23", "A24", "A25", "A26", "B24", "B13", "B16", "B3",
    "B1", "B14", "B18", "B2", "B4", "B5", "B8", "B12", "B17", "B11", "B15", "B9",
    "B23", "B25", "B26", "B27", "B28", "B29", "B30", "B31", "B32", "C1", "B20", "B10",
    "B6", "B7", "B19", "B21", "B22", "C13", "C14", "C2", "C3", "C4", "C21", "C5",
    "C6", "C10", "C11", "C15", "C19", "C7", "C8", "D3", "C9", "C20", "C16", "C17",
    "D4", "D22", "D15", "C12", "C18", "C22", "C23", "C24", "C25", "C26", "C27", "C28",
    "C29", "D16", "D23", "D8", "D9", "D17", "D11", "D1", "D2", "D19", "D12", "D6",
    "D5", "D18", "D13", "D7", "D14", "D20", "D21", "D10", "D24", "D25", "D26", "E16",
    "E11", "E1", "E15", "E14", "F16", "F14", "F1", "A12", "A19", "E17", "E8", "E18",
    "E19", "E2", "E12", "E3", "E9", "E5", "F9", "E4", "E6", "E10", "E13", "E7",
    "E20", "E21", "E22", "E23", "E24", "F17", "F18", "F19", "F20", "F21", "F22", "F23",
    "F24", "F25", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10",
    "M11", "M12", "M13", "M14", "M15", "G18", "G1", "G15", "G16", "G2", "G3", "G11",
    "G4", "G9", "G5", "G6", "G19", "G12", "G13", "G10", "G17", "G14", "G7", "G20",
    "F10", "F6", "G8", "F11", "G21",
]

PALETTE_IDS_BY_SIZE = {
    16: ["H2", "H1", "H3", "H4", "H5", "H7", "F5", "A6", "A7", "A4", "B3", "B5", "B8", "C3", "C5", "C8"],
    24: ["H2", "H1", "H3", "H4", "H5", "H7", "F5", "A6", "A7", "A4", "B3", "B5", "B8", "C3", "C5", "C8", "D9", "D6", "D7", "E2", "E4", "G1", "G5", "G7"],
    48: ["H2", "H1", "H3", "H4", "H5", "H7", "F13", "F5", "F8", "A11", "A13", "A6", "A10", "A7", "A4", "B3", "B5", "B8", "B12", "C13", "C2", "C3", "C5", "C6", "C10", "C11", "C7", "C8", "D3", "D15", "D9", "D19", "D6", "D18", "D13", "D7", "D21", "E8", "E2", "E3", "E4", "E7", "G1", "G9", "G5", "G13", "G7", "G8"],
    72: ["H2", "H1", "H3", "H4", "H5", "H7", "F13", "F5", "F8", "F7", "A11", "A13", "A6", "A10", "A7", "A3", "A4", "B3", "B14", "B18", "B5", "B8", "B12", "B17", "B20", "B10", "B7", "B19", "C13", "C2", "C3", "C5", "C6", "C10", "C11", "C7", "C8", "D3", "C16", "D15", "D16", "D8", "D9", "D11", "D2", "D19", "D12", "D6", "D18", "D13", "D7", "D14", "D20", "D21", "E1", "E8", "E2", "E12", "E3", "E5", "E4", "E13", "E7", "G1", "G2", "G3", "G9", "G5", "G13", "G7", "F10", "G8"],
    96: ["H2", "H1", "H3", "H4", "H5", "H7", "F12", "F2", "F3", "F13", "A14", "F4", "F5", "F8", "F7", "A11", "A13", "A6", "A10", "A7", "A3", "A4", "B3", "B14", "B18", "B5", "B8", "B12", "B17", "B20", "B10", "B7", "B19", "C13", "C2", "C3", "C5", "C6", "C10", "C11", "C7", "C8", "D3", "C16", "D15", "D16", "D8", "D9", "D11", "D2", "D19", "D12", "D6", "D5", "D18", "D13", "D7", "D14", "D20", "D21", "E11", "E1", "E15", "E14", "F14", "F1", "E8", "E2", "E12", "E3", "E9", "E5", "F9", "E4", "E6", "E10", "E13", "E7", "M5", "M6", "M9", "M12", "G1", "G2", "G3", "G9", "G5", "G13", "G17", "G14", "G7", "F10", "F6", "G8", "F11", "H6"],
    120: ["H2", "H1", "H12", "H3", "H4", "H5", "H6", "H7", "F12", "F2", "F3", "F13", "A14", "F4", "F5", "F8", "A11", "A5", "A13", "A6", "A9", "A10", "A7", "A1", "A15", "A3", "A4", "A8", "B13", "B16", "B3", "B1", "B14", "B18", "B2", "B4", "B5", "B8", "B12", "B17", "B11", "B15", "C1", "B20", "B10", "B6", "B7", "B19", "C13", "C14", "C2", "C3", "C4", "C5", "C6", "C10", "C11", "C15", "C7", "C8", "D3", "C9", "C16", "C17", "D15", "D16", "D8", "D9", "D17", "D11", "D1", "D2", "D19", "D12", "D6", "D5", "D18", "D13", "D7", "D14", "D20", "D21", "E11", "E1", "E15", "E14", "F14", "F1", "A12", "E8", "E2", "E12", "E3", "E9", "E5", "F9", "E4", "E6", "E10", "E13", "E7", "M5", "M6", "M9", "M12", "G1", "G2", "G3", "G9", "G5", "G6", "G13", "G17", "G14", "G7", "F10", "F6", "G8", "F11", "F7"],
    221: REFERENCE_BEAD_IDS_221,
}

REFERENCE_IMAGE_PATH = Path(__file__).resolve().parent.parent / "色卡参考" / "2c4793d49f462c4efbf3c095dde0036e.png"
DEFAULT_BEAD_PALETTE: list[dict[str, Any]] = []


def get_default_palette() -> list[dict[str, Any]]:
    """返回完整 221 色参考色卡。"""
    return DEFAULT_BEAD_PALETTE


def get_palette_by_size(color_count: int) -> list[dict[str, Any]]:
    """按选择的颜色数量返回对应参考色卡。"""
    palette_by_id = {item["bead_id"]: item for item in DEFAULT_BEAD_PALETTE}
    bead_ids = PALETTE_IDS_BY_SIZE.get(color_count, REFERENCE_BEAD_IDS_221[:color_count])
    return [palette_by_id[bead_id] for bead_id in bead_ids if bead_id in palette_by_id]


def match_to_palette(
    rgb: tuple[int, int, int] | list[int] | np.ndarray,
    palette: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """将任意 RGB 颜色匹配到色卡中 RGB 欧氏距离最近的颜色。"""
    palette = palette or DEFAULT_BEAD_PALETTE
    if not palette:
        raise ValueError("palette 不能为空。")

    rgb_array = np.asarray(rgb, dtype=np.float32).reshape(1, 3)
    palette_rgb = np.asarray([item["rgb"] for item in palette], dtype=np.float32)

    # 当前使用 RGB 欧氏距离；后续可在此处替换为 LAB/CIEDE2000 色差。
    distances = ((palette_rgb - rgb_array) ** 2).sum(axis=1)
    matched = palette[int(np.argmin(distances))]
    return matched.copy()


def map_pattern_to_palette(
    pattern_array: np.ndarray,
    palette: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """将整张拼豆图纸映射到预设色卡，并生成色卡颜色统计表。"""
    if pattern_array.ndim != 3 or pattern_array.shape[2] != 3:
        raise ValueError("pattern_array 必须是 height x width x 3 的 RGB 数组。")

    palette = palette or DEFAULT_BEAD_PALETTE
    pixels = pattern_array.reshape(-1, 3)
    unique_colors, inverse = np.unique(pixels, axis=0, return_inverse=True)

    matched_items = [match_to_palette(color, palette) for color in unique_colors]
    matched_rgb = np.asarray([item["rgb"] for item in matched_items], dtype=np.uint8)
    pattern_array_palette = matched_rgb[inverse].reshape(pattern_array.shape)
    bead_color_table = _build_bead_color_table(pattern_array_palette, palette)
    return pattern_array_palette, bead_color_table


def _load_reference_palette() -> list[dict[str, Any]]:
    """从 221 色参考图采样 RGB，并绑定真实色号。"""
    try:
        image = Image.open(REFERENCE_IMAGE_PATH).convert("RGB")
        array = np.asarray(image, dtype=np.uint8)
        left, top, right, bottom = 16, 184, 768, 1104
        columns, rows = 12, 19
        cell_width = (right - left) / columns
        cell_height = (bottom - top) / rows
        palette = []
        for index, bead_id in enumerate(REFERENCE_BEAD_IDS_221):
            row = index // columns
            column = index % columns
            x0 = int(left + column * cell_width + 6)
            x1 = int(left + (column + 1) * cell_width - 6)
            y0 = int(top + row * cell_height + 6)
            y1 = int(top + (row + 1) * cell_height - 6)
            region = array[y0:y1, x0:x1].reshape(-1, 3)
            rgb = tuple(int(value) for value in np.median(region, axis=0))
            palette.append(
                {
                    "bead_id": bead_id,
                    "name_cn": f"色号{bead_id}",
                    "name_en": f"Bead {bead_id}",
                    "rgb": rgb,
                }
            )
        return palette
    except Exception:
        return [
            {"bead_id": bead_id, "name_cn": f"色号{bead_id}", "name_en": f"Bead {bead_id}", "rgb": (128, 128, 128)}
            for bead_id in REFERENCE_BEAD_IDS_221
        ]


def _build_bead_color_table(
    pattern_array_palette: np.ndarray,
    palette: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """根据映射后的图纸统计每个拼豆色号的用量。"""
    pixels = pattern_array_palette.reshape(-1, 3)
    colors, counts = np.unique(pixels, axis=0, return_counts=True)
    total = int(counts.sum())
    order = np.argsort(-counts)

    table: list[dict[str, Any]] = []
    for index in order:
        rgb = tuple(int(value) for value in colors[index])
        matched = match_to_palette(rgb, palette)
        count = int(counts[index])
        table.append(
            {
                "bead_id": matched["bead_id"],
                "name_cn": matched["name_cn"],
                "name_en": matched["name_en"],
                "rgb": matched["rgb"],
                "count": count,
                "percent": round(count / total * 100, 2) if total else 0.0,
            }
        )

    return table


DEFAULT_BEAD_PALETTE = _load_reference_palette()
