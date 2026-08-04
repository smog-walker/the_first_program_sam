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


def _add_center_line(doc: Document, text: str, font_name: str, size_pt: int, bold: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    _set_run_font(r, font_name, size_pt, bold=bold)


def _add_cover_kv(doc: Document, label: str, value: str) -> None:
    p = doc.add_paragraph()
    r1 = p.add_run(label)
    _set_run_font(r1, "宋体", 12, bold=False)
    r2 = p.add_run(value)
    _set_run_font(r2, "宋体", 12, bold=False)


def _wrap_text_to_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> str:
    lines: list[str] = []
    for raw in text.splitlines():
        chars = list(raw)
        cur = ""
        for ch in chars:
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


def _add_body_title(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(text)
    _set_run_font(r, "黑体", 14, bold=True)


def _add_para(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    r = p.add_run(text)
    _set_run_font(r, "宋体", 12, bold=False)


def main() -> int:
    project_root = Path(__file__).resolve().parent
    out_path = project_root / "太原科技大学大学生创新创业训练研究报告_本项目.docx"
    asset_dir = project_root / "innovation_report_assets"
    asset_dir.mkdir(parents=True, exist_ok=True)

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    _set_normal_style(doc)

    _add_center_line(doc, "太原科技大学", "黑体", 16, bold=True)
    _add_center_line(doc, "大学生创新创业训练项目研究报告", "黑体", 18, bold=True)

    doc.add_paragraph("")
    _add_cover_kv(doc, "项目名称： ", "基于 YOLOv8 + SAM 的爆堆图像分析系统")
    _add_cover_kv(doc, "项目编号： ", "（待填写）")
    _add_cover_kv(doc, "项目负责人： ", "（待填写）")
    _add_cover_kv(doc, "专业班级： ", "（待填写）")
    _add_cover_kv(doc, "所属学院： ", "（待填写）")
    _add_cover_kv(doc, "指导教师： ", "（待填写）")
    _add_cover_kv(doc, "执行年限： ", "（待填写，例如：2024 年 5 月至 2025 年 5 月）")
    _add_cover_kv(doc, "电    话: ", "（待填写）")
    _add_cover_kv(doc, "E-mail: ", "（待填写）")
    doc.add_paragraph("")
    _add_center_line(doc, f"{datetime.now().year} 年 {datetime.now().month} 月", "宋体", 12, bold=False)

    doc.add_page_break()

    _add_body_title(doc, "项目研究总结报告（可加页）")

    _add_para(
        doc,
        "爆堆图像存在光照变化、粉尘遮挡、岩块堆叠粘连与边界模糊等情况，导致传统阈值分割或基于边缘的分割算法在复杂现场条件下鲁棒性不足，容易出现欠分割、过分割及相邻岩块误融合等问题。本项目围绕爆堆矿岩图像的自动化分析需求，构建了“检测定位 + 高精度分割 + 统计分析 + 结果导出”的桌面端处理流程，提升了分割质量与分析效率。",
    )

    _add_body_title(doc, "1. 研究内容与技术路线")
    _add_para(
        doc,
        "本项目采用两阶段协同方案：首先通过 YOLOv8 对爆堆图像中的目标区域进行检测，生成候选框（Box）；随后以候选框为主提示信息，结合中心区域多点提示等策略引导 SAM（Segment Anything Model）在局部区域生成高精度分割掩膜（Mask）。在获得实例分割结果后，进一步进行轮廓提取、面积等统计指标计算，并在桌面端完成可视化与导出。",
    )

    fig1 = asset_dir / "fig1_技术路线.png"
    _create_placeholder_image(
        fig1,
        "图1 技术路线示意图",
        "替换为：YOLO 检测 + SAM 分割的流程图\n建议包含：输入图像、Box、Prompt、Mask、统计与导出",
    )
    _add_figure(doc, fig1, "图1 技术路线示意图（占位图，建议替换为更清晰流程图）")

    _add_body_title(doc, "2. 系统实现与功能模块")
    _add_para(
        doc,
        "系统以 PySide6 构建桌面端交互界面，支持爆堆图像导入、参数设置、分析执行、结果查看与导出。核心业务逻辑包括：YOLO 模型加载与阈值过滤、SAM 分割调用与提示生成、结果掩膜后处理与轮廓绘制、统计信息汇总与可视化展示等。用户可通过阈值、质量等级与快速模式等参数在速度与精度之间进行权衡，以适配不同现场数据质量与处理时效要求。",
    )

    fig2 = asset_dir / "fig2_主界面.png"
    _create_placeholder_image(
        fig2,
        "图2 软件主界面",
        "替换为：软件启动后的主界面截图\n建议包含：菜单/工具栏/参数区/图像区/结果区",
    )
    _add_figure(doc, fig2, "图2 软件主界面（占位图，需替换为真实界面截图）")

    _add_body_title(doc, "3. 性能优化与效果评估")
    _add_para(
        doc,
        "在工程侧，为提升端侧处理效率与交互体验，本项目对关键计算环节进行了优化：在图像处理、特征提取与 YOLO 后处理等模块引入 Cython 加速以降低纯 Python 实现的性能开销；在流程侧通过阈值门控、质量等级与快速模式等策略减少不必要的计算并提升整体吞吐。综合测试表明，该方案能够在复杂爆堆场景下获得较稳定的分割效果，并显著改善人工处理效率。",
    )

    _add_body_title(doc, "4. 关键结果展示与导出")
    _add_para(
        doc,
        "系统在完成分割后提供掩膜叠加与轮廓展示，便于直观核验；同时输出统计信息以支持后续分析与汇报。当前已优先实现 PNG 结果导出，可将叠加结果图保存为图片文件，满足阶段性成果提交与现场记录需求。",
    )

    fig3 = asset_dir / "fig3_结果示例.png"
    _create_placeholder_image(
        fig3,
        "图3 分割结果示例",
        "替换为：分割完成后的叠加结果截图\n建议包含：掩膜/轮廓叠加 + 统计/结果面板（可选）",
    )
    _add_figure(doc, fig3, "图3 分割结果示例（占位图，需替换为真实结果截图）")

    _add_body_title(doc, "5. 总结与展望")
    _add_para(
        doc,
        "本项目完成了爆堆矿岩图像“检测—分割—统计—可视化—导出”的桌面端闭环，实现了 YOLOv8 与 SAM 的协同分割方案，并在工程侧通过 Cython 与参数化策略提升了可用性与处理效率。后续将从数据层补充更多复杂工况样本、从算法层增强粘连目标分离与边界细化能力、从产品层完善结构化报表导出与批处理任务管理，以进一步提升系统的工程落地能力。",
    )

    try:
        doc.save(out_path)
        print(str(out_path))
    except PermissionError:
        alt = project_root / f"太原科技大学大学生创新创业训练研究报告_本项目_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
        doc.save(alt)
        print(str(alt))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

