"""运行日志模块。"""

from datetime import datetime
from pathlib import Path


LOG_PATH = Path("run_log.txt")


def write_run_log(
    image_name: str,
    grid_size: tuple[int, int],
    color_count: int,
    export_path: str,
) -> None:
    """记录一次生成操作的核心信息。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    width, height = grid_size

    log_text = (
        f"[{now}] "
        f"输入图片={image_name}; "
        f"图纸尺寸={width}x{height}; "
        f"颜色数量={color_count}; "
        f"导出路径={export_path}\n"
    )

    LOG_PATH.write_text(
        LOG_PATH.read_text(encoding="utf-8") + log_text if LOG_PATH.exists() else log_text,
        encoding="utf-8",
    )
