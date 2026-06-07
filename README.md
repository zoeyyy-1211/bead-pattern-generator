# 一键生成拼豆图纸 Bead Pattern Generator

面向拼豆爱好者的图片转图纸工具，把喜欢的图片转换成可打印、可照着拼的彩色图纸和编号图纸。

当前支持：

- 上传 `jpg`、`jpeg`、`png` 图片
- 主体提取、色卡匹配和手动修色
- 彩色图纸、编号图纸、图例和分板渲染
- PNG、PDF、Excel 和 ZIP 导出
- 16、24、48、72、96、120、221 七档拼豆色卡
- 29×29、58×58 和自定义拼豆板规格

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行项目

```bash
streamlit run app.py
```

## 在线部署

项目可直接部署到 Streamlit Community Cloud，入口文件选择 `app.py`。

图片仅用于当前会话中的图纸生成，不进入素材库或模型训练。云端实例重启后，临时导出文件可能被清理。

## 项目结构

```text
bead-pattern-generator/
├── app.py
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── image_processing.py
│   ├── color_quantization.py
│   ├── bead_palette.py
│   ├── pattern_render.py
│   ├── export_utils.py
│   └── logger_utils.py
├── sample_data/
└── output/
```
