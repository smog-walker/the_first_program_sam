from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


def _set_run_font(run, name: str, size_pt: int, bold: bool = False) -> None:
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size_pt)
    run.bold = bold


def _iter_source_files(project_root: Path) -> List[Path]:
    include_globs = [
        "app/**/*.py",
        "app/**/*.pyx",
        "tests/**/*.py",
        "scripts/**/*.py",
        "generate_*.py",
        "setup_cython.py",
    ]
    files: List[Path] = []
    for g in include_globs:
        files.extend(project_root.glob(g))

    uniq: List[Path] = []
    seen = set()
    for p in files:
        try:
            rp = p.resolve()
        except Exception:
            continue
        if not rp.is_file():
            continue
        if rp in seen:
            continue
        seen.add(rp)
        uniq.append(rp)

    uniq.sort(key=lambda p: p.relative_to(project_root).as_posix())
    return uniq


def _add_title(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(title)
    _set_run_font(r, "黑体", 20, bold=True)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run("（全量源代码汇编）")
    _set_run_font(r2, "黑体", 12, bold=True)

    doc.add_paragraph("")


def _add_file_header(doc: Document, rel_path: str) -> None:
    h = doc.add_heading("", level=1)
    r = h.add_run(rel_path)
    _set_run_font(r, "黑体", 14, bold=True)


def _add_code_block(doc: Document, lines: List[str]) -> None:
    for line in lines:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(line)
        _set_run_font(r, "Consolas", 9, bold=False)


def main() -> int:
    project_root = Path(__file__).resolve().parent
    out_path = project_root / "源代码文档.docx"

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)

    normal = doc.styles["Normal"]
    normal.font.name = "宋体"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(12)

    _add_title(doc, "源代码文档")

    files = _iter_source_files(project_root)
    for idx, fp in enumerate(files):
        rel = fp.relative_to(project_root).as_posix()
        _add_file_header(doc, rel)
        text = fp.read_text(encoding="utf-8", errors="replace")
        _add_code_block(doc, text.splitlines())
        if idx != len(files) - 1:
            doc.add_page_break()

    doc.save(out_path)
    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

