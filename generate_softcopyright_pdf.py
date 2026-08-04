from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Page:
    lines: Tuple[str, ...]

    @property
    def non_empty_count(self) -> int:
        return sum(1 for l in self.lines if l.strip() != "")


def _collect_source_files(project_root: Path) -> List[Path]:
    src_root = project_root / "app"
    files: List[Path] = []
    for ext in (".py", ".pyx"):
        files.extend(src_root.rglob(f"*{ext}"))
    files = [p for p in files if p.is_file()]

    def sort_key(p: Path) -> Tuple[int, str]:
        rel = p.relative_to(project_root).as_posix()
        if rel == "app/main.py":
            group = 0
        elif rel == "app/main_yolo_sam.py":
            group = 1
        elif rel.startswith("app/ui/"):
            group = 2
        elif rel.startswith("app/core/"):
            group = 3
        elif rel.startswith("app/widgets/"):
            group = 4
        else:
            group = 5
        return group, rel

    files.sort(key=sort_key)
    return files


def _read_lines(files: Sequence[Path]) -> List[str]:
    all_lines: List[str] = []
    for fp in files:
        text = fp.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        all_lines.extend(lines)
    return all_lines


def _take_pages_from_start(
    lines: Sequence[str],
    page_count: int,
    min_non_empty_lines: int,
) -> Tuple[List[Page], int]:
    pages: List[Page] = []
    idx = 0
    n = len(lines)
    for _ in range(page_count):
        page_lines: List[str] = []
        non_empty = 0
        while idx < n and non_empty < min_non_empty_lines:
            line = lines[idx]
            page_lines.append(line)
            if line.strip() != "":
                non_empty += 1
            idx += 1
        if non_empty < min_non_empty_lines:
            raise RuntimeError("Source does not have enough lines to fill the required start pages.")
        pages.append(Page(lines=tuple(page_lines)))
    return pages, idx


def _take_pages_from_end(
    lines: Sequence[str],
    page_count: int,
    min_non_empty_lines: int,
) -> Tuple[List[Page], int]:
    pages_rev: List[Page] = []
    idx = len(lines) - 1
    for _ in range(page_count):
        page_lines_rev: List[str] = []
        non_empty = 0
        while idx >= 0 and non_empty < min_non_empty_lines:
            line = lines[idx]
            page_lines_rev.append(line)
            if line.strip() != "":
                non_empty += 1
            idx -= 1
        if non_empty < min_non_empty_lines:
            raise RuntimeError("Source does not have enough lines to fill the required end pages.")
        page_lines = list(reversed(page_lines_rev))
        pages_rev.append(Page(lines=tuple(page_lines)))
    pages = list(reversed(pages_rev))
    return pages, idx


def _load_mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\cour.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _compute_line_height(font: ImageFont.ImageFont) -> int:
    bbox = font.getbbox("Ag")
    height = bbox[3] - bbox[1]
    return max(8, height + 2)


def _render_pdf(
    pages: Sequence[Page],
    output_pdf: Path,
    dpi: int = 150,
    margin_px: int = 40,
) -> None:
    a4_w_in, a4_h_in = 8.27, 11.69
    page_w = int(a4_w_in * dpi)
    page_h = int(a4_h_in * dpi)

    max_lines_in_pages = max(len(p.lines) for p in pages)
    font_size = 9
    font = _load_mono_font(font_size)
    line_h = _compute_line_height(font)
    max_lines_fit = (page_h - 2 * margin_px) // line_h

    while max_lines_in_pages > max_lines_fit and font_size > 4:
        font_size -= 1
        font = _load_mono_font(font_size)
        line_h = _compute_line_height(font)
        max_lines_fit = (page_h - 2 * margin_px) // line_h

    if max_lines_in_pages > max_lines_fit:
        raise RuntimeError("Unable to fit content into pages without changing code content.")

    images: List[Image.Image] = []
    for p in pages:
        img = Image.new("RGB", (page_w, page_h), "white")
        draw = ImageDraw.Draw(img)
        x = margin_px
        y = margin_px
        for line in p.lines:
            draw.text((x, y), line, font=font, fill="black")
            y += line_h
        images.append(img)

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        output_pdf,
        "PDF",
        resolution=dpi,
        save_all=True,
        append_images=images[1:],
    )


def main() -> int:
    project_root = Path(__file__).resolve().parent
    files = _collect_source_files(project_root)
    lines = _read_lines(files)

    min_non_empty = 50
    head_pages, head_end_idx = _take_pages_from_start(lines, page_count=30, min_non_empty_lines=min_non_empty)
    tail_pages, tail_start_idx = _take_pages_from_end(lines, page_count=30, min_non_empty_lines=min_non_empty)

    if head_end_idx > tail_start_idx:
        raise RuntimeError("Not enough source code to produce distinct head/tail sections.")

    pages = head_pages + tail_pages
    if len(pages) != 60:
        raise RuntimeError("Internal error: page count mismatch.")

    for i, p in enumerate(pages, start=1):
        if p.non_empty_count < min_non_empty:
            raise RuntimeError(f"Page {i} has fewer than {min_non_empty} non-empty lines.")

    output_pdf = project_root / "程序鉴别材料_源码_60页.pdf"
    _render_pdf(pages, output_pdf=output_pdf)
    print(str(output_pdf))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
