"""一键拼豆图纸生成器的 Streamlit 入口。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
import numpy as np

from src.bead_palette import get_palette_by_size, map_pattern_to_palette
from src.color_quantization import pattern_array_to_image
from src.export_utils import export_excel, export_pdf, export_png, export_zip
from src.image_processing import generate_bead_pattern_with_mask, load_image
from src.logger_utils import write_run_log
from src.pattern_render import render_color_pattern, render_legend, render_symbol_pattern


VERSION = "v0.6.0 核心创作版"
PALETTE_OPTIONS = {
    "16 色基础色卡": 16,
    "24 色常用色卡": 24,
    "48 色进阶色卡": 48,
    "72 色丰富色卡": 72,
    "96 色高级色卡": 96,
    "120 色完整常用色卡": 120,
    "221 色全量参考色卡": 221,
}
st.set_page_config(
    page_title="一键生成拼豆图纸",
    page_icon="PB",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    """渲染产品化页面，并用按钮触发生成和导出。"""
    _init_state()
    _inject_app_style()
    _render_header()

    with st.sidebar:
        params = _render_sidebar()

    if params["generate_clicked"]:
        _handle_generate(params)
    _render_creator_page()

    _render_footer()


def _render_creator_page() -> None:
    """渲染创作台结果区域。"""
    result = st.session_state.get("result")
    if result:
        _render_result_overview(result)
        tabs = st.tabs(["效果预览", "彩色图纸", "编号图纸", "颜色统计", "导出"])
        with tabs[0]:
            _render_preview_tab(result)
        with tabs[1]:
            _render_color_pattern_tab(result)
        with tabs[2]:
            _render_symbol_pattern_tab(result)
        with tabs[3]:
            _render_stats_tab(result)
        with tabs[4]:
            _render_export_tab(result)
    else:
        _render_empty_state()


def _render_header() -> None:
    """渲染页面顶部标题和说明。"""
    st.markdown(
        """
        <div class="brand-band">
            <div class="bead-mark" aria-hidden="true">
                <span></span><span></span><span></span>
                <span></span><span></span><span></span>
                <span></span><span></span><span></span>
            </div>
            <div>
                <h1>一键生成拼豆图纸</h1>
                <p>把喜欢的图片，变成可以照着拼的图纸</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _inject_app_style() -> None:
    """注入清新、轻量的页面样式，并汉化上传组件。"""
    st.markdown(
        """
        <style>
        :root {
            --coral: #f25567;
            --coral-soft: #fff0f2;
            --mint: #dff5e8;
            --sky: #e9f4ff;
            --yellow: #fff4c7;
            --ink: #30303a;
            --muted: #747480;
            --line: #e8e7ec;
        }
        .stApp {
            background:
                linear-gradient(180deg, #fffafb 0, #ffffff 260px);
            color: var(--ink);
        }
        [data-testid="stAppViewContainer"] > .main .block-container {
            max-width: 1120px;
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        [data-testid="stSidebar"] {
            background: #fff;
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.72rem;
        }
        [data-testid="stSidebar"] h2 {
            font-size: 1.3rem;
            margin-bottom: 0;
        }
        [data-testid="stSidebar"] h3 {
            font-size: 1rem;
        }
        .brand-band {
            display: flex;
            align-items: center;
            gap: 16px;
            padding: 8px 0 22px;
            border-bottom: 1px solid var(--line);
            margin-bottom: 20px;
        }
        .brand-band h1 {
            margin: 0;
            color: var(--ink);
            font-size: clamp(1.7rem, 3vw, 2.35rem);
            line-height: 1.15;
            letter-spacing: 0;
        }
        .brand-band p {
            margin: 6px 0 0;
            color: var(--muted);
            font-size: 0.98rem;
        }
        .bead-mark {
            display: grid;
            grid-template-columns: repeat(3, 11px);
            gap: 3px;
            flex: 0 0 auto;
        }
        .bead-mark span {
            width: 11px;
            height: 11px;
            border-radius: 3px;
            background: var(--coral);
        }
        .bead-mark span:nth-child(2),
        .bead-mark span:nth-child(4),
        .bead-mark span:nth-child(6),
        .bead-mark span:nth-child(8) { background: #6ec7a2; }
        .bead-mark span:nth-child(3),
        .bead-mark span:nth-child(7) { background: #78b9ed; }
        .bead-mark span:nth-child(5) { background: #f4c84d; }
        .empty-workspace {
            min-height: 410px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            text-align: center;
            border: 1px dashed #efb8c0;
            background: #fff;
            padding: 42px 24px;
            border-radius: 8px;
        }
        .empty-workspace h2 {
            margin: 18px 0 8px;
            font-size: 1.45rem;
            color: var(--ink);
        }
        .empty-workspace p {
            margin: 0;
            color: var(--muted);
        }
        .pixel-heart {
            display: grid;
            grid-template-columns: repeat(5, 13px);
            gap: 3px;
        }
        .pixel-heart i {
            width: 13px;
            height: 13px;
            border-radius: 3px;
            background: transparent;
        }
        .pixel-heart i.on { background: var(--coral); }
        .result-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin: 0 0 18px;
        }
        .result-strip > div {
            padding: 12px 14px;
            border: 1px solid var(--line);
            border-radius: 7px;
            background: #fff;
        }
        .result-strip > div:nth-child(1) { border-top: 3px solid var(--coral); }
        .result-strip > div:nth-child(2) { border-top: 3px solid #6ec7a2; }
        .result-strip > div:nth-child(3) { border-top: 3px solid #78b9ed; }
        .result-strip > div:nth-child(4) { border-top: 3px solid #f4c84d; }
        .result-strip strong {
            display: block;
            font-size: 1.05rem;
            color: var(--ink);
        }
        .result-strip span {
            color: var(--muted);
            font-size: 0.78rem;
        }
        .section-note {
            padding: 10px 13px;
            margin-bottom: 12px;
            border-left: 3px solid var(--coral);
            background: var(--coral-soft);
            color: #65464c;
            font-size: 0.9rem;
        }
        .material-placeholder {
            display: grid;
            place-items: center;
            min-height: 150px;
            border: 1px dashed #efb8c0;
            border-radius: 7px;
            background: var(--coral-soft);
            color: #a65b66;
            font-weight: 700;
        }
        [data-testid="stSidebar"] [role="radiogroup"]:first-of-type {
            gap: 4px;
        }
        [data-testid="stSidebar"] [role="radiogroup"]:first-of-type label {
            padding: 7px 9px;
            border-radius: 6px;
        }
        div[data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid var(--line);
        }
        button[data-baseweb="tab"] {
            padding-left: 12px;
            padding-right: 12px;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: var(--coral);
        }
        div[data-testid="stExpander"] {
            border-color: var(--line);
            border-radius: 7px;
            background: #fff;
        }
        div.stButton > button[kind="primary"] {
            width: 100%;
            min-height: 44px;
            border: 0;
            border-radius: 7px;
            background: var(--coral);
            font-weight: 700;
        }
        div.stButton > button[kind="primary"]:hover {
            background: #df4357;
        }
        [data-testid="stFileUploaderDropzone"] {
            border: 1px dashed #ef9eaa;
            border-radius: 8px;
            background: var(--coral-soft);
        }
        [data-testid="stFileUploaderDropzone"] > div > div {
            font-size: 0;
        }
        [data-testid="stFileUploaderDropzone"] > div > div::before {
            content: "把喜欢的图片放到这里吧";
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--ink);
        }
        [data-testid="stFileUploaderDropzone"] small {
            font-size: 0;
        }
        [data-testid="stFileUploaderDropzone"] small::before {
            content: "单个文件不超过 200MB，支持 JPG、JPEG、PNG";
            font-size: 0.8rem;
        }
        [data-testid="stFileUploaderDropzone"] button {
            font-size: 0;
        }
        [data-testid="stFileUploaderDropzone"] button::before {
            content: "选择图片";
            font-size: 0.9rem;
        }
        [data-testid="stAlert"] {
            border-radius: 7px;
        }
        [data-testid="stImage"] img {
            border-radius: 6px;
        }
        @media (max-width: 760px) {
            [data-testid="stAppViewContainer"] > .main .block-container {
                padding: 1rem 1rem 2rem;
            }
            .brand-band {
                padding-top: 2px;
                margin-bottom: 14px;
            }
            .brand-band h1 { font-size: 1.65rem; }
            .brand-band p { font-size: 0.9rem; }
            .result-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .empty-workspace {
                min-height: 300px;
                padding: 32px 18px;
            }
            button[data-baseweb="tab"] {
                padding-left: 8px;
                padding-right: 8px;
                font-size: 0.86rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> dict[str, Any]:
    """渲染左侧参数栏。"""
    st.header("制作设置")
    st.caption("选好图片，简单调整后就可以开始啦")
    uploaded_file = st.file_uploader("上传图片", type=["jpg", "jpeg", "png"])
    target_width = st.selectbox(
        "图纸宽度",
        options=[16, 24, 32, 48, 64, 96],
        index=2,
        format_func=lambda value: f"{value} 格",
    )
    board_label = st.selectbox(
        "拼豆板规格",
        options=["29 x 29 标准方板", "58 x 58 大板 / 4块标准板", "自定义板尺寸"],
        index=0,
    )
    board_size = (29, 29)
    if board_label == "58 x 58 大板 / 4块标准板":
        board_size = (58, 58)
    elif board_label == "自定义板尺寸":
        board_width = st.number_input("板宽格数", min_value=1, max_value=200, value=29, step=1)
        board_height = st.number_input("板高格数", min_value=1, max_value=200, value=29, step=1)
        board_size = (int(board_width), int(board_height))

    palette_label = st.selectbox("可用色卡范围", options=list(PALETTE_OPTIONS.keys()), index=0)
    max_colors = PALETTE_OPTIONS[palette_label]
    remove_background = st.toggle(
        "只保留图片主体",
        value=False,
        help="开启后会自动识别并留空背景区域。",
    )

    with st.expander("更多设置", expanded=False):
        height_mode = st.radio("图纸高度", options=["按原图自动计算", "手动设置"], horizontal=False)
        target_height = None
        if height_mode == "手动设置":
            target_height = st.number_input("高度格数", min_value=1, max_value=300, value=32, step=1)

        use_dithering = st.checkbox("开启抖动", value=False)
        if remove_background:
            background_tolerance = st.slider("背景识别范围", min_value=10, max_value=100, value=35, step=5)
            preserve_edge_detail = st.checkbox("保留主体边缘细节", value=True)
        else:
            background_tolerance = 35
            preserve_edge_detail = True
        show_grid = st.checkbox("显示网格", value=True)
        show_index = st.checkbox("显示行列编号", value=True)
        cell_size = st.slider("单格显示大小", min_value=14, max_value=36, value=20, step=2)

    generate_clicked = st.button("生成拼豆图纸", type="primary")

    return {
        "uploaded_file": uploaded_file,
        "target_width": target_width,
        "target_height": target_height,
        "max_colors": max_colors,
        "palette_label": palette_label,
        "board_label": board_label,
        "board_size": board_size,
        "use_dithering": use_dithering,
        "remove_background": remove_background,
        "background_tolerance": background_tolerance,
        "preserve_edge_detail": preserve_edge_detail,
        "use_palette_matching": True,
        "show_grid": show_grid,
        "show_index": show_index,
        "cell_size": cell_size,
        "generate_clicked": generate_clicked,
    }


def _render_empty_state() -> None:
    """展示简洁的创作台空状态。"""
    heart_cells = "".join(
        f"<i class=\"{'on' if index in {0, 1, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 17} else ''}\"></i>"
        for index in range(20)
    )
    st.markdown(
        f"""
        <div class="empty-workspace">
            <div class="pixel-heart" aria-hidden="true">{heart_cells}</div>
            <h2>从一张喜欢的图片开始</h2>
            <p>在左侧选择图片，点击“生成拼豆图纸”</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_result_overview(result: dict[str, Any]) -> None:
    """在结果顶部展示最重要的制作信息。"""
    width, height = result["final_image"].size
    bead_count = _active_bead_count(result.get("mask_array"), width * height)
    board_count = result["board_info"]["total_boards"]
    st.success("图纸生成好啦")
    st.markdown(
        f"""
        <div class="result-strip">
            <div><strong>{width} × {height}</strong><span>图纸格数</span></div>
            <div><strong>{board_count} 块</strong><span>预计拼豆板</span></div>
            <div><strong>{len(result['bead_color_table'])} 色</strong><span>实际使用颜色</span></div>
            <div><strong>{bead_count} 颗</strong><span>实际拼豆数量</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _handle_generate(params: dict[str, Any]) -> None:
    """根据当前参数生成图纸，并保存到 session_state。"""
    uploaded_file = params["uploaded_file"]
    if uploaded_file is None:
        st.warning("请先上传一张图片。")
        return

    progress = st.progress(0)
    status = st.empty()
    try:
        status.info("正在准备你的图片...")
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        original_image = load_image(uploaded_file)

        status.info("正在挑选合适的拼豆颜色...")
        progress.progress(25)
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        pattern_array, color_table, mask_array = generate_bead_pattern_with_mask(
            uploaded_file,
            target_width=params["target_width"],
            target_height=params["target_height"],
            max_colors=params["max_colors"],
            use_dithering=params["use_dithering"],
            remove_background=params["remove_background"],
            background_tolerance=params["background_tolerance"],
            preserve_edge_detail=params["preserve_edge_detail"],
        )

        status.info("正在匹配拼豆色号...")
        progress.progress(55)
        if params["use_palette_matching"]:
            palette = get_palette_by_size(params["max_colors"])
            final_pattern_array, bead_color_table = map_pattern_to_palette(pattern_array, palette)
            bead_color_table = _build_table_from_palette_pattern(final_pattern_array, palette, mask_array)
            result_caption = "色卡匹配后图纸"
        else:
            final_pattern_array = pattern_array
            bead_color_table = _cluster_color_table(color_table)
            result_caption = "聚类后图纸"

        if mask_array is not None:
            final_pattern_array, mask_array = _align_subject_to_board(
                final_pattern_array,
                mask_array,
                params["board_size"],
            )
            if params["use_palette_matching"]:
                bead_color_table = _build_table_from_palette_pattern(final_pattern_array, palette, mask_array)

        status.info("正在画出清晰的拼豆图纸...")
        progress.progress(80)
        board_info = _calculate_board_info(final_pattern_array.shape, params["board_size"])
        render_params = {**params, "mask_array": mask_array}
        rendered = _render_result_assets(final_pattern_array, bead_color_table, render_params)

        result = {
            "image_name": Path(uploaded_file.name).name,
            "original_image": original_image,
            "auto_pattern_array": final_pattern_array.copy(),
            "edited_pattern_array": final_pattern_array.copy(),
            "mask_array": mask_array,
            "palette": get_palette_by_size(params["max_colors"]),
            "bead_color_table": bead_color_table,
            "board_info": board_info,
            "render_params": render_params,
            **rendered,
            "caption": result_caption,
            "palette_label": params["palette_label"],
            "palette_size": params["max_colors"],
            "board_label": params["board_label"],
            "board_size": params["board_size"],
            "export_paths": [],
            "zip_path": None,
        }
        st.session_state.result = result
        progress.progress(100)
        status.empty()
    except Exception as exc:
        status.error(f"生成失败：{exc}")
    finally:
        progress.empty()


def _render_preview_tab(result: dict[str, Any] | None) -> None:
    """展示原图和生成结果预览。"""
    if not result:
        st.info("请先在左侧上传图片并点击“生成图纸”。")
        return

    left, right = st.columns(2)
    with left:
        st.subheader("你的原图")
        st.image(result["original_image"], use_column_width=True)
    with right:
        st.subheader("拼豆效果")
        st.image(result["final_image"], caption=result["caption"], use_column_width=True)
    if result.get("mask_array") is not None:
        st.subheader("主体保留范围")
        st.image(_render_mask_preview(result["original_image"], result["mask_array"]), use_column_width=True)


def _render_color_pattern_tab(result: dict[str, Any] | None) -> None:
    """展示彩色图纸。"""
    if not result:
        st.info("生成后这里会显示可打印图纸。")
        return

    st.markdown(
        '<div class="section-note">红色粗线是拼豆板边界，黑色粗线帮助每 5 / 10 格计数。</div>',
        unsafe_allow_html=True,
    )
    st.image(result["color_pattern_image"], use_column_width=True)


def _render_symbol_pattern_tab(result: dict[str, Any] | None) -> None:
    """展示编号图纸和颜色图例。"""
    if not result:
        st.info("生成后这里会显示编号图纸。")
        return

    st.markdown(
        '<div class="section-note">每个格子里的色号对应下方图例，可直接照着图纸拼。</div>',
        unsafe_allow_html=True,
    )
    st.image(result["symbol_pattern_image"], use_column_width=True)
    st.subheader("颜色图例")
    st.image(result["legend_image"], use_column_width=True)


def _render_stats_tab(result: dict[str, Any] | None) -> None:
    """展示颜色用量统计表。"""
    if not result:
        st.info("生成后这里会显示颜色用量统计。")
        return

    _render_result_summary(result)
    st.caption("实际使用颜色数由图片内容和色卡匹配结果决定，不一定等于所选色卡范围。")
    st.dataframe(_table_rows(result["bead_color_table"]), hide_index=True)
    _render_color_edit_tools(result)


def _render_export_tab(result: dict[str, Any] | None) -> None:
    """展示导出按钮、下载按钮和导出文件列表。"""
    if not result:
        st.info("生成图纸后可以在这里导出文件。")
        return

    st.subheader("下载你的图纸")
    st.caption("默认设置已经适合普通 A4 打印，需要分板或调整方向时再修改。")
    paper_size = st.selectbox("纸张大小", options=["A4"], index=0)
    orientation = st.selectbox("页面方向", options=["自动", "纵向", "横向"], index=0)
    pdf_mode = st.selectbox("图纸模式", options=["按板块分页", "整图缩放", "按固定行列分页"], index=0)
    fixed_cols = fixed_rows = None
    if pdf_mode == "按固定行列分页":
        fixed_cols = st.number_input("每页列数", min_value=1, max_value=200, value=result["board_size"][0], step=1)
        fixed_rows = st.number_input("每页行数", min_value=1, max_value=200, value=result["board_size"][1], step=1)
    show_page_legend = st.checkbox("每页显示颜色图例", value=True)
    show_page_info = st.checkbox("显示页码和行列范围", value=True)

    export_settings = {
        "paper_size": paper_size,
        "orientation": orientation,
        "pdf_mode": pdf_mode,
        "fixed_cols": int(fixed_cols) if fixed_cols else None,
        "fixed_rows": int(fixed_rows) if fixed_rows else None,
        "show_page_legend": show_page_legend,
        "show_page_info": show_page_info,
    }

    if st.button("导出当前结果", type="primary"):
        _handle_export(result, export_settings)

    if result.get("export_paths"):
        st.subheader("导出文件列表")
        for path in result["export_paths"]:
            st.write(str(path))

    zip_path = result.get("zip_path")
    if zip_path and Path(zip_path).exists():
        with open(zip_path, "rb") as zip_file:
            st.download_button(
                "下载 ZIP 包",
                data=zip_file.read(),
                file_name=Path(zip_path).name,
                mime="application/zip",
            )


def _handle_export(result: dict[str, Any], export_settings: dict[str, Any]) -> None:
    """将当前结果导出为 PNG、Excel、PDF 和 ZIP。"""
    try:
        output_dir = Path("output") / datetime.now().strftime("%Y%m%d_%H%M%S")
        original_preview = result["original_image"].copy()
        original_preview.thumbnail((1200, 1200))

        final_array = result["edited_pattern_array"]
        active_beads = _active_bead_count(result.get("mask_array"), int(final_array.shape[0] * final_array.shape[1]))
        blank_cells = int(final_array.shape[0] * final_array.shape[1]) - active_beads
        skipped_empty_boards = _count_empty_boards(result)
        export_paths = [
            export_png(original_preview, output_dir / "original_preview.png"),
            export_png(result["color_pattern_image"], output_dir / "color_pattern_full.png"),
            export_png(result["symbol_pattern_image"], output_dir / "symbol_pattern_full.png"),
            export_png(result["legend_image"], output_dir / "legend.png"),
            export_excel(result["bead_color_table"], result["pattern_matrix"], output_dir / "bead_count.xlsx"),
            export_pdf(
                result["color_pattern_image"],
                result["symbol_pattern_image"],
                result["legend_image"],
                output_dir / "bead_pattern.pdf",
                {
                    "width": final_array.shape[1],
                    "height": final_array.shape[0],
                    "total_beads": int(final_array.shape[0] * final_array.shape[1]),
                    "active_beads": active_beads,
                    "blank_cells": blank_cells,
                    "color_count": len(result["bead_color_table"]),
                    "palette_label": result["palette_label"],
                    "board_info": result["board_info"],
                    "export_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "skipped_empty_boards": skipped_empty_boards,
                },
                pattern_array=final_array,
                mask_array=result.get("mask_array"),
                bead_color_table=result["bead_color_table"],
                board_size=result["board_size"],
                export_settings=export_settings,
            ),
        ]
        export_paths.extend(_export_board_pngs(result, output_dir))
        zip_path = export_zip(export_paths, output_dir / "bead_pattern_package.zip")
        export_paths.append(zip_path)

        result["export_paths"] = export_paths
        result["zip_path"] = zip_path
        st.session_state.result = result
        write_run_log(
            image_name=result["image_name"],
            grid_size=result["final_image"].size,
            color_count=len(result["bead_color_table"]),
            export_path=str(zip_path),
        )
        st.success("导出完成。")
    except Exception as exc:
        st.error(f"导出失败：{exc}")


def _render_footer() -> None:
    """渲染页面底部说明。"""
    st.divider()
    left, right = st.columns([2, 1])
    with left:
        st.caption("图片仅用于本次图纸生成，不进入素材库或模型训练。")
    with right:
        st.caption(f"一键生成拼豆图纸 {VERSION}")


def _init_state() -> None:
    """初始化页面状态。"""
    if "result" not in st.session_state:
        st.session_state.result = None



def _render_result_summary(result: dict[str, Any]) -> None:
    """展示图纸尺寸、色卡范围和拼豆板需求。"""
    width, height = result["final_image"].size
    active_beads = _active_bead_count(result.get("mask_array"), width * height)
    blank_cells = width * height - active_beads
    board = result["board_info"]
    st.info(
        f"图纸尺寸：{width} x {height} 格；"
        f"可用色卡范围：{result['palette_size']} 色；"
        f"实际使用颜色：{len(result['bead_color_table'])} 色；"
        f"主体颗数：{active_beads} 颗；"
        f"空白格：{blank_cells} 格"
    )
    st.success(
        f"拼豆板规格：{result['board_label']}；"
        f"横向 {board['boards_x']} 块，纵向 {board['boards_y']} 块，共 {board['total_boards']} 块；"
        f"实际覆盖范围：{board['covered_width']} x {board['covered_height']} 格；"
        f"右侧空余 {board['empty_right']} 格，下方空余 {board['empty_bottom']} 格。"
    )


def _render_color_edit_tools(result: dict[str, Any]) -> None:
    """提供单色替换、合并颜色和恢复自动结果。"""
    st.subheader("手动修色 / 合并颜色")
    current_ids = [row["bead_id"] for row in result["bead_color_table"]]
    palette_options = [item["bead_id"] for item in result["palette"]]
    if not current_ids:
        st.warning("当前没有可编辑的主体颜色。")
        return

    with st.expander("颜色替换", expanded=False):
        st.caption("选择一行原色号，再选择目标色号，应用后整张图纸中的该色号都会替换。")
        source_id = st.selectbox("要替换的色号", options=current_ids, key="replace_source")
        recommendation = _recommend_replacement_color(result, source_id)
        if recommendation:
            _render_replacement_recommendation(recommendation)
            if st.button("使用推荐色"):
                st.session_state["replace_target"] = recommendation["bead_id"]
        target_id = st.selectbox("替换为", options=palette_options, key="replace_target")
        if st.button("应用颜色替换"):
            _apply_color_replacements(result, {source_id: target_id})

    with st.expander("合并相近颜色", expanded=False):
        merge_sources = st.multiselect("选择要合并的色号", options=current_ids, key="merge_sources")
        merge_target = st.selectbox("合并到", options=palette_options, key="merge_target")
        if st.button("应用颜色合并"):
            _apply_color_replacements(result, {source: merge_target for source in merge_sources})

    if st.button("恢复自动匹配结果"):
        _restore_auto_result(result)


def _render_result_assets(pattern_array, bead_color_table, params: dict[str, Any]) -> dict[str, Any]:
    """根据当前图纸数组和参数重新渲染页面与导出资产。"""
    mask_array = params.get("mask_array")
    final_image = pattern_array_to_image(pattern_array)
    color_pattern_image = render_color_pattern(
        pattern_array,
        cell_size=params["cell_size"],
        show_grid=params["show_grid"],
        show_index=params["show_index"],
        board_size=params["board_size"],
        mask_array=mask_array,
    )
    symbol_pattern_image = render_symbol_pattern(
        pattern_array,
        bead_color_table,
        cell_size=max(18, params["cell_size"] + 4),
        show_grid=params["show_grid"],
        show_index=params["show_index"],
        board_size=params["board_size"],
        mask_array=mask_array,
    )
    legend_image = render_legend(bead_color_table)
    return {
        "final_image": final_image,
        "color_pattern_image": color_pattern_image,
        "symbol_pattern_image": symbol_pattern_image,
        "legend_image": legend_image,
        "pattern_matrix": _build_pattern_matrix(pattern_array, bead_color_table, mask_array),
    }


def _apply_color_replacements(result: dict[str, Any], replacements: dict[str, str]) -> None:
    """按色号替换当前编辑图纸，并刷新统计与图纸。"""
    replacements = {source: target for source, target in replacements.items() if source and target and source != target}
    if not replacements:
        st.warning("请选择需要替换或合并的不同色号。")
        return

    palette_by_id = {item["bead_id"]: item for item in result["palette"]}
    current_by_id = {row["bead_id"]: row for row in result["bead_color_table"]}
    edited = result["edited_pattern_array"].copy()
    for source_id, target_id in replacements.items():
        source = current_by_id.get(source_id)
        target = palette_by_id.get(target_id)
        if not source or not target:
            continue
        source_rgb = tuple(int(value) for value in source["rgb"])
        target_rgb = tuple(int(value) for value in target["rgb"])
        mask = (edited == source_rgb).all(axis=2)
        if result.get("mask_array") is not None:
            mask &= result["mask_array"]
        edited[mask] = target_rgb

    result["edited_pattern_array"] = edited
    result["bead_color_table"] = _build_table_from_palette_pattern(edited, result["palette"], result.get("mask_array"))
    result.update(_render_result_assets(edited, result["bead_color_table"], _render_params_with_mask(result)))
    result["export_paths"] = []
    result["zip_path"] = None
    st.session_state.result = result
    st.success("修色已应用。")


def _recommend_replacement_color(result: dict[str, Any], source_id: str) -> dict[str, Any] | None:
    """根据原色、当前主色调和可用色卡推荐替换色。"""
    source_row = next((row for row in result["bead_color_table"] if row["bead_id"] == source_id), None)
    if not source_row:
        return None

    source_rgb = np.asarray(source_row["rgb"], dtype=np.float32)
    other_rows = [row for row in result["bead_color_table"] if row["bead_id"] != source_id]
    if other_rows:
        weights = np.asarray([row["count"] for row in other_rows], dtype=np.float32)
        context_rgbs = np.asarray([row["rgb"] for row in other_rows], dtype=np.float32)
        context_rgb = np.average(context_rgbs, axis=0, weights=weights)
    else:
        context_rgb = source_rgb

    used_ids = {row["bead_id"] for row in result["bead_color_table"]}
    best_item = None
    best_score = float("inf")
    for item in result["palette"]:
        if item["bead_id"] == source_id:
            continue
        candidate_rgb = np.asarray(item["rgb"], dtype=np.float32)
        source_distance = float(np.linalg.norm(candidate_rgb - source_rgb))
        context_distance = float(np.linalg.norm(candidate_rgb - context_rgb))
        used_bonus = -18.0 if item["bead_id"] in used_ids else 0.0
        score = source_distance * 0.7 + context_distance * 0.3 + used_bonus
        if score < best_score:
            best_score = score
            best_item = item

    if not best_item:
        return None

    reason = "接近原色，并与当前图纸主色调更协调。"
    if best_item["bead_id"] in used_ids:
        reason = "接近原色，且图纸中已使用该色，可减少颜色种类。"

    return {
        "bead_id": best_item["bead_id"],
        "rgb": best_item["rgb"],
        "reason": reason,
    }


def _render_replacement_recommendation(recommendation: dict[str, Any]) -> None:
    """在页面展示推荐替换色。"""
    rgb = tuple(int(value) for value in recommendation["rgb"])
    st.markdown(
        (
            "<div style='display:flex;align-items:center;gap:10px;margin:8px 0;'>"
            f"<div style='width:28px;height:28px;border:1px solid #777;background:{_rgb_to_css(rgb)};'></div>"
            f"<div>推荐替换色：<strong>{recommendation['bead_id']}</strong> "
            f"<span style='color:#666;'>RGB {rgb}</span><br>"
            f"<span style='color:#666;font-size:0.9em;'>{recommendation['reason']}</span></div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _restore_auto_result(result: dict[str, Any]) -> None:
    """恢复自动匹配后的初始图纸。"""
    restored = result["auto_pattern_array"].copy()
    result["edited_pattern_array"] = restored
    result["bead_color_table"] = _build_table_from_palette_pattern(restored, result["palette"], result.get("mask_array"))
    result.update(_render_result_assets(restored, result["bead_color_table"], _render_params_with_mask(result)))
    result["export_paths"] = []
    result["zip_path"] = None
    st.session_state.result = result
    st.success("已恢复自动匹配结果。")


def _build_table_from_palette_pattern(pattern_array, palette: list[dict[str, Any]], mask_array=None) -> list[dict[str, Any]]:
    """根据当前编辑图纸重新统计色号用量。"""
    palette_by_rgb = {tuple(int(value) for value in item["rgb"]): item for item in palette}
    pixels = pattern_array[mask_array] if mask_array is not None else pattern_array.reshape(-1, 3)
    if pixels.size == 0:
        return []
    colors, counts = np.unique(pixels, axis=0, return_counts=True)
    total = int(counts.sum())
    order = np.argsort(-counts)
    table = []
    for index in order:
        rgb = tuple(int(value) for value in colors[index])
        item = palette_by_rgb.get(rgb, {"bead_id": str(rgb), "name_cn": "未知色", "name_en": "Unknown", "rgb": rgb})
        count = int(counts[index])
        table.append(
            {
                "bead_id": item["bead_id"],
                "name_cn": item["name_cn"],
                "name_en": item["name_en"],
                "rgb": item["rgb"],
                "count": count,
                "percent": round(count / total * 100, 2) if total else 0.0,
            }
        )
    return table


def _calculate_board_info(shape, board_size: tuple[int, int]) -> dict[str, int]:
    """计算拼豆板数量、覆盖范围和空余格数。"""
    height, width = int(shape[0]), int(shape[1])
    board_width, board_height = board_size
    boards_x = (width + board_width - 1) // board_width
    boards_y = (height + board_height - 1) // board_height
    covered_width = boards_x * board_width
    covered_height = boards_y * board_height
    return {
        "width": width,
        "height": height,
        "board_width": board_width,
        "board_height": board_height,
        "boards_x": boards_x,
        "boards_y": boards_y,
        "total_boards": boards_x * boards_y,
        "covered_width": covered_width,
        "covered_height": covered_height,
        "empty_right": covered_width - width,
        "empty_bottom": covered_height - height,
    }


def _align_subject_to_board(pattern_array, mask_array, board_size: tuple[int, int]):
    """将主体尽量移动到拼豆板边界内，减少一侧空白导致另一侧跨板。"""
    mask = np.asarray(mask_array, dtype=bool)
    if not mask.any():
        return pattern_array, mask

    rows, cols = np.where(mask)
    row_min, row_max = int(rows.min()), int(rows.max())
    col_min, col_max = int(cols.min()), int(cols.max())
    subject_height = row_max - row_min + 1
    subject_width = col_max - col_min + 1
    board_width, board_height = board_size

    target_row = _fit_start_inside_board_span(row_min, subject_height, board_height)
    target_col = _fit_start_inside_board_span(col_min, subject_width, board_width)
    row_shift = target_row - row_min
    col_shift = target_col - col_min
    if row_shift == 0 and col_shift == 0:
        return pattern_array, mask

    shifted_pattern = np.full_like(pattern_array, 255)
    shifted_mask = np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    source_rows, source_cols = np.where(mask)
    target_rows = source_rows + row_shift
    target_cols = source_cols + col_shift
    valid = (target_rows >= 0) & (target_rows < height) & (target_cols >= 0) & (target_cols < width)
    shifted_pattern[target_rows[valid], target_cols[valid]] = pattern_array[source_rows[valid], source_cols[valid]]
    shifted_mask[target_rows[valid], target_cols[valid]] = True
    return shifted_pattern, shifted_mask


def _fit_start_inside_board_span(current_start: int, subject_size: int, board_size: int) -> int:
    """计算主体在当前或所需拼豆板范围内的居中起点。"""
    if board_size <= 0:
        return current_start
    span_start = (current_start // board_size) * board_size
    span_count = max(1, (subject_size + board_size - 1) // board_size)
    span_size = span_count * board_size
    return span_start + max(0, (span_size - subject_size) // 2)


def _render_params_with_mask(result: dict[str, Any]) -> dict[str, Any]:
    """返回包含当前 mask 的渲染参数。"""
    return {**result["render_params"], "mask_array": result.get("mask_array")}


def _active_bead_count(mask_array, fallback_total: int) -> int:
    """统计实际需要拼的主体颗数。"""
    if mask_array is None:
        return int(fallback_total)
    return int(np.asarray(mask_array, dtype=bool).sum())


def _render_mask_preview(original_image, mask_array) -> Any:
    """生成主体提取预览图：主体保留，背景淡化。"""
    preview = original_image.convert("RGB").resize((mask_array.shape[1], mask_array.shape[0]))
    array = np.asarray(preview, dtype=np.uint8).copy()
    mask = np.asarray(mask_array, dtype=bool)
    array[~mask] = (array[~mask] * 0.25 + np.array([245, 245, 245]) * 0.75).astype(np.uint8)
    return pattern_array_to_image(array)


def _rgb_to_css(rgb: tuple[int, int, int]) -> str:
    """将 RGB 转为 CSS 颜色字符串。"""
    red, green, blue = (int(value) for value in rgb)
    return f"rgb({red}, {green}, {blue})"


def _export_board_pngs(result: dict[str, Any], output_dir: Path) -> list[Path]:
    """按板块导出编号图纸 PNG。"""
    from src.pattern_render import render_symbol_pattern_region

    paths = []
    array = result["edited_pattern_array"]
    board_width, board_height = result["board_size"]
    mask_array = result.get("mask_array")
    height, width = array.shape[:2]
    for row_start in range(0, height, board_height):
        for col_start in range(0, width, board_width):
            row_end = min(row_start + board_height, height)
            col_end = min(col_start + board_width, width)
            if mask_array is not None and not mask_array[row_start:row_end, col_start:col_end].any():
                continue
            board_row = row_start // board_height + 1
            board_col = col_start // board_width + 1
            image = render_symbol_pattern_region(
                array,
                result["bead_color_table"],
                row_start,
                row_end,
                col_start,
                col_end,
                cell_size=max(18, result["render_params"]["cell_size"] + 4),
                show_grid=True,
                show_index=True,
                board_size=result["board_size"],
                mask_array=mask_array,
            )
            paths.append(export_png(image, output_dir / f"symbol_board_r{board_row}_c{board_col}.png"))
    return paths


def _count_empty_boards(result: dict[str, Any]) -> int:
    """统计主体提取后完全为空的板块数量。"""
    mask_array = result.get("mask_array")
    if mask_array is None:
        return 0
    board_width, board_height = result["board_size"]
    height, width = mask_array.shape
    empty_count = 0
    for row_start in range(0, height, board_height):
        for col_start in range(0, width, board_width):
            row_end = min(row_start + board_height, height)
            col_end = min(col_start + board_width, width)
            if not mask_array[row_start:row_end, col_start:col_end].any():
                empty_count += 1
    return empty_count


def _cluster_color_table(color_table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """将聚类颜色表转换为页面统一使用的色卡表结构。"""
    return [
        {
            "bead_id": f"K{row['color_id']:03d}",
            "name_cn": "聚类色",
            "name_en": "Cluster Color",
            "rgb": row["rgb"],
            "count": row["count"],
            "percent": row["percent"],
        }
        for row in color_table
    ]


def _table_rows(bead_color_table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """转换颜色统计表为页面展示格式。"""
    return [
        {
            "色号": row["bead_id"],
            "RGB": str(row["rgb"]),
            "数量": row["count"],
            "占比": f"{row['percent']}%",
        }
        for row in bead_color_table
    ]


def _build_pattern_matrix(final_pattern_array, bead_color_table, mask_array=None):
    """把 RGB 图纸数组转换为 bead_id 矩阵。"""
    rgb_to_bead_id = {
        tuple(int(value) for value in row["rgb"]): row["bead_id"]
        for row in bead_color_table
    }
    return [
        [
            "" if mask_array is not None and not mask_array[row_index, col_index]
            else rgb_to_bead_id.get(tuple(int(value) for value in pixel), "")
            for col_index, pixel in enumerate(row)
        ]
        for row_index, row in enumerate(final_pattern_array)
    ]


if __name__ == "__main__":
    main()
