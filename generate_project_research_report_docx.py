from __future__ import annotations

from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from PIL import Image, ImageDraw, ImageFont


def _set_run_font(run, name: str, size_pt: int, bold: bool = False) -> None:
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size_pt)
    run.bold = bold


def _set_normal_style(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "宋体"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(12)


def _add_title_page(doc: Document, title: str, subtitle: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(title)
    _set_run_font(r, "黑体", 20, bold=True)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run(subtitle)
    _set_run_font(r2, "黑体", 12, bold=True)

    p3 = doc.add_paragraph()
    p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r3 = p3.add_run(datetime.now().strftime("%Y-%m-%d"))
    _set_run_font(r3, "宋体", 12, bold=False)

    doc.add_page_break()


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading("", level=level)
    r = h.add_run(text)
    _set_run_font(r, "黑体", 14 if level == 1 else 12, bold=True)


def _add_paragraph(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    r = p.add_run(text)
    _set_run_font(r, "宋体", 12, bold=False)


def _wrap_text_to_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> str:
    lines: list[str] = []
    for raw in text.splitlines():
        words = list(raw)
        cur = ""
        for ch in words:
            test = cur + ch
            bbox = draw.textbbox((0, 0), test, font=font)
            if bbox[2] - bbox[0] <= max_width:
                cur = test
            else:
                if cur:
                    lines.append(cur)
                cur = ch
        if cur:
            lines.append(cur)
    return "\n".join(lines)


def _create_placeholder_image(
    path: Path,
    title: str,
    spec: str,
    size: tuple[int, int] = (1280, 720),
) -> None:
    img = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(img)
    margin = 30
    draw.rectangle(
        (margin, margin, size[0] - margin, size[1] - margin),
        outline=(255, 0, 0),
        width=5,
    )
    try:
        font_title = ImageFont.truetype("arial.ttf", 42)
        font_body = ImageFont.truetype("arial.ttf", 26)
    except Exception:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()

    title_wrapped = _wrap_text_to_width(draw, title, font_title, size[0] - 2 * margin - 20)
    spec_wrapped = _wrap_text_to_width(draw, spec, font_body, size[0] - 2 * margin - 20)

    title_bbox = draw.multiline_textbbox((0, 0), title_wrapped, font=font_title, spacing=10, align="center")
    spec_bbox = draw.multiline_textbbox((0, 0), spec_wrapped, font=font_body, spacing=6, align="center")

    total_h = (title_bbox[3] - title_bbox[1]) + 30 + (spec_bbox[3] - spec_bbox[1])
    start_y = (size[1] - total_h) // 2

    draw.multiline_text(
        (size[0] // 2, start_y),
        title_wrapped,
        fill=(0, 0, 0),
        font=font_title,
        spacing=10,
        anchor="ma",
        align="center",
    )
    draw.multiline_text(
        (size[0] // 2, start_y + (title_bbox[3] - title_bbox[1]) + 30),
        spec_wrapped,
        fill=(0, 0, 0),
        font=font_body,
        spacing=6,
        anchor="ma",
        align="center",
    )

    img.save(path)


def _add_figure(doc: Document, image_path: Path, caption: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    r.add_picture(str(image_path), width=Cm(15.5))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rr = cap.add_run(caption)
    _set_run_font(rr, "宋体", 11, bold=False)


def main() -> int:
    project_root = Path(__file__).resolve().parent
    out_path = project_root / "项目研究总结报告.docx"
    asset_dir = project_root / "report_assets"
    asset_dir.mkdir(parents=True, exist_ok=True)

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    _set_normal_style(doc)

    _add_title_page(
        doc,
        "项目研究总结报告",
        "基于 YOLOv8 + SAM 的爆堆矿岩智能分割与统计分析系统（桌面端）",
    )

    _add_heading(doc, "1. 研究背景与目标", level=1)
    _add_paragraph(
        doc,
        "爆堆图像中矿岩块度与分布是矿山生产组织、装运调度与破碎筛分优化的重要依据。传统人工圈定与估算效率较低且主观性较强。",
    )
    _add_paragraph(
        doc,
        "本项目面向爆堆实景图像，研究并实现“目标检测定位 + 高精度分割 + 统计分析 + 可视化导出”的一体化桌面软件，提升处理效率与结果一致性。",
    )

    fig1 = asset_dir / "fig01_应用场景.png"
    _create_placeholder_image(fig1, "图1 应用场景示例图", "替换为：1 张爆堆现场原始照片\n要求：复杂背景/光照变化/遮挡堆叠更贴近实况")
    _add_figure(doc, fig1, "图1 应用场景示例图（占位图，需替换为爆堆现场原始照片）")

    _add_heading(doc, "2. 数据准备与标注组织", level=1)
    _add_paragraph(
        doc,
        "数据层面围绕爆堆矿岩检测与分割需求开展图像样本整理、清洗、格式统一与标注配置，并在工程上形成可复用的数据组织方式与训练配置文件，以支撑模型训练、验证与迭代评估。",
    )
    _add_paragraph(
        doc,
        "可选插图建议：数据样例与标注示意（1–2 张，包含原始图与标注可视化）。",
    )

    _add_heading(doc, "3. 技术路线与模型方案", level=1)
    _add_paragraph(
        doc,
        "整体采用“YOLOv8 检测 + SAM 精细分割”的两阶段方案：先用检测模型在全图中定位候选目标框，再用分割模型在候选区域内生成高质量实例掩膜。",
    )
    _add_paragraph(
        doc,
        "针对爆堆场景目标堆叠与背景复杂问题，结合提示策略（如收缩框、中心区域多点提示等）提升分割稳定性。",
    )

    fig3 = asset_dir / "fig03_流程图.png"
    _create_placeholder_image(
        fig3,
        "图3 YOLO + SAM 协同流程图",
        "输入图像 → YOLO 检测(Box) → Prompt 生成 → SAM 分割(Mask)\n→ 后处理/统计 → 可视化叠加 → 导出归档",
    )
    _add_figure(doc, fig3, "图3 YOLO + SAM 协同流程图（示意图）")

    _add_heading(doc, "4. 系统设计与软件实现", level=1)
    _add_paragraph(
        doc,
        "系统形态为桌面端离线推理工具：在本地加载模型权重并完成推理与可视化交互，适用于现场快速分析与离线处理。",
    )
    _add_paragraph(
        doc,
        "软件采用 PySide6 构建主界面与交互流程，业务层完成检测、分割、后处理与统计展示，并在关键计算环节引入 Cython 加速以提升端侧性能。",
    )

    fig4 = asset_dir / "fig04_架构图.png"
    _create_placeholder_image(
        fig4,
        "图4 软件架构示意图",
        "UI(导入/显示/导出/交互)\n↔ 参数管理(阈值/质量/快速模式)\n→ 推理集成器(Box/Prompt/Mask)\n→ YOLO 检测模块 + SAM 分割模块\n→ 后处理/统计/可视化",
    )
    _add_figure(doc, fig4, "图4 软件架构示意图（示意图）")

    _add_heading(doc, "5. 关键功能与执行情况", level=1)
    _add_paragraph(
        doc,
        "本项目已完成从图像导入、参数设置到一键分析、结果展示与导出的完整闭环。软件支持加载爆堆图像并进行缩放浏览；在主界面提供阈值、质量等级、快速模式与轮廓显示等参数以便现场快速试参；执行分析后输出分割掩膜叠加效果并同步展示统计信息；并优先打通 PNG 导出链路，支持保存叠加结果图以便留存与汇报。",
    )

    fig5 = asset_dir / "fig05_主界面.png"
    _create_placeholder_image(fig5, "图5 主界面启动截图", "替换为：软件启动后的主界面截图\n建议包含：菜单/工具栏/参数区/结果区")
    _add_figure(doc, fig5, "图5 主界面启动截图（占位图，需替换为真实软件界面截图）")
    _add_paragraph(
        doc,
        "可选插图建议：导入图片操作截图、参数设置界面截图、执行分析中的状态/进度截图（各 1 张）。",
    )

    fig9 = asset_dir / "fig09_结果查看.png"
    _create_placeholder_image(fig9, "图9 结果查看", "替换为：分割完成后的叠加结果图 + 统计/结果面板截图")
    _add_figure(doc, fig9, "图9 结果查看（占位图，需替换为结果截图）")
    _add_paragraph(
        doc,
        "可选插图建议：结果导出流程截图（导出按钮/保存对话框/导出后文件示例，任选其一）。",
    )

    _add_heading(doc, "6. 工程优化与效果", level=1)
    _add_paragraph(
        doc,
        "为提升端侧处理效率与交互体验，本项目对关键计算环节进行工程优化：在图像处理、特征提取与后处理等模块引入 Cython 加速，以降低纯 Python 实现的性能开销。",
    )
    _add_paragraph(
        doc,
        "同时通过参数化方式支持阈值与质量等级调节，可根据不同爆堆场景在“速度—精度”之间进行权衡，提升现场可用性。",
    )

    _add_paragraph(
        doc,
        "可选插图建议：同一张图在不同参数/提示策略下的结果对比（2 张并排），用于体现“速度—精度”权衡与鲁棒性提升。",
    )

    _add_heading(doc, "7. 结论与不足", level=1)
    _add_paragraph(
        doc,
        "项目完成了爆堆图像“检测—分割—统计—可视化—导出”的桌面端闭环，实现 YOLOv8 与 SAM 的协同，提高了分割精细度与可用性，并通过端侧优化增强了交互效率。",
    )
    _add_paragraph(
        doc,
        "在复杂遮挡、强光阴影与高密度堆叠场景下仍可能出现欠分割或误分割；导出格式目前优先完成 PNG，结构化报表与更丰富统计项仍有扩展空间。",
    )

    _add_heading(doc, "8. 后续工作建议", level=1)
    _add_paragraph(doc, "数据层：补充不同天气、光照、拍摄高度、矿种的爆堆样本，建立更系统的评测集。")
    _add_paragraph(doc, "算法层：引入粘连目标分离策略与更稳健后处理规则，增强边界与实例一致性。")
    _add_paragraph(doc, "产品层：完善结构化导出、批处理队列、结果版本管理与复核回流闭环。")

    _add_heading(doc, "附录 A：需要替换的图片清单", level=1)
    _add_paragraph(doc, "图1：爆堆现场原始照片（建议 1 张）。")
    _add_paragraph(doc, "图5：软件主界面启动截图（1 张）。")
    _add_paragraph(doc, "图9：结果查看截图（1–2 张，含叠加结果与面板）。")
    _add_paragraph(doc, "可选：数据样例与标注示意（1–2 张）。")
    _add_paragraph(doc, "可选：导入/参数设置/执行分析/导出流程等过程截图（各 1 张）。")
    _add_paragraph(doc, "可选：不同参数/策略的对比结果（2 张并排）。")

    try:
        doc.save(out_path)
        print(str(out_path))
    except PermissionError:
        alt_name = f"项目研究总结报告_更新版_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
        alt_path = project_root / alt_name
        doc.save(alt_path)
        print(str(alt_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
