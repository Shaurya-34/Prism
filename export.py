"""Export layer for the Final Report.

Reads the already-rendered markdown from the Final Report widget and writes it
to disk as Markdown (.md), Plain Text (.txt), or PDF (.pdf). No pipeline logic
lives here — it only transforms and saves a string it is handed.

PDF backend: fpdf2 (pure-Python, zero system libraries). See the note in
_write_pdf for why this over weasyprint.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

# Human labels for the modal / messages.
FORMATS = {"md": "Markdown", "txt": "Plain Text", "pdf": "PDF"}


# ---------------------------------------------------------------------------
# Paths & filenames
# ---------------------------------------------------------------------------
def report_dir() -> Path:
    """Where exports are saved. Defaults to ~/agent-reports; override with
    PRISM_REPORTS_DIR (e.g. a mounted volume in Docker). Created on demand."""
    d = Path(os.environ.get("PRISM_REPORTS_DIR") or (Path.home() / "agent-reports"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sanitize(task: str, maxlen: int = 60) -> str:
    """Turn arbitrary task text into a filesystem-safe slug."""
    slug = task.strip().lower()
    slug = re.sub(r"[^\w\s-]", "", slug)   # drop anything not word/space/hyphen
    slug = re.sub(r"[\s_]+", "-", slug)    # spaces/underscores -> hyphens
    slug = re.sub(r"-+", "-", slug).strip("-")
    return slug[:maxlen].strip("-") or "report"


def build_filename(task: str, ext: str) -> str:
    stamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    return f"{_sanitize(task)}-{stamp}.{ext}"


def friendly_path(path: Path) -> str:
    """Display path with the home dir collapsed to ~ for the status bar."""
    home = str(Path.home())
    text = str(path)
    return text.replace(home, "~", 1) if text.startswith(home) else text


# ---------------------------------------------------------------------------
# Plain text: strip markdown down to clean prose
# ---------------------------------------------------------------------------
def markdown_to_text(md: str) -> str:
    text = re.sub(r"```.*?```", "", md, flags=re.S)   # fenced code blocks
    text = re.sub(r"`([^`]*)`", r"\1", text)          # inline code

    out_lines: list[str] = []
    for line in text.splitlines():
        # horizontal rule -> blank
        if re.fullmatch(r"\s*([-*_])\1{2,}\s*", line):
            out_lines.append("")
            continue
        # table separator row (|---|:--:|) -> drop entirely
        if "|" in line and re.fullmatch(r"\s*\|?[\s:\-|]+\|?\s*", line):
            continue
        # table data row -> space-separated cells
        if line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            out_lines.append("   ".join(cells))
            continue
        line = re.sub(r"^\s{0,3}#{1,6}\s*", "", line)  # headers
        line = re.sub(r"^\s*>\s?", "", line)           # blockquote marker
        line = re.sub(r"^\s*[-*+]\s+", "", line)       # bullet symbols
        out_lines.append(line)

    text = "\n".join(out_lines)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)  # images -> alt text
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)   # links -> visible text
    text = text.replace("**", "").replace("__", "")        # bold markers
    text = re.sub(r"(?<!\w)[*_]([^*_]+)[*_](?!\w)", r"\1", text)  # *italic*/_italic_
    text = text.replace("*", "")
    text = re.sub(r"\n{3,}", "\n\n", text)                  # collapse blank runs
    return text.strip() + "\n"


# ---------------------------------------------------------------------------
# PDF: render markdown with headers / bold / bullets preserved
# ---------------------------------------------------------------------------
# fpdf2 core fonts (Helvetica) are latin-1 only, so map the common unicode the
# LLM emits and replace anything else rather than crash.
_UNICODE_MAP = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "…": "...", "•": "-",
    " ": " ", "→": "->", "✓": "[x]", "✗": "[x]",
}


def _latin1(text: str) -> str:
    for k, v in _UNICODE_MAP.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


def _inline_cleanup(seg: str) -> str:
    """Reduce inline markdown (links, code, italics) to plain text."""
    seg = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", seg)  # images -> alt
    seg = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", seg)   # links -> text
    seg = seg.replace("`", "")                            # inline code
    seg = re.sub(r"(?<!\w)[*_]([^*_]+)[*_](?!\w)", r"\1", seg)  # italics
    return seg


def _write_inline(pdf, text: str, size: int, bold: bool = False, italic: bool = False) -> None:
    """Write a line, honouring **bold** spans. Wrapping is handled by write()."""
    cur_bold = bold
    for seg in re.split(r"(\*\*)", text):
        if seg == "**":
            cur_bold = not cur_bold
            continue
        if not seg:
            continue
        style = ("B" if cur_bold else "") + ("I" if italic else "")
        pdf.set_font("Helvetica", style, size)
        pdf.write(6, _latin1(_inline_cleanup(seg)))


def _write_pdf(md: str, path: Path) -> None:
    # fpdf2 over weasyprint: pure Python, no system libs (no Pango/Cairo/GDK),
    # so it won't break a Docker build. Trade-off is manual markdown rendering,
    # which this function does for headers, bold, and lists.
    from fpdf import FPDF

    _HEADER_SIZE = {1: 20, 2: 16, 3: 14, 4: 12, 5: 11, 6: 11}

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(20, 20, 20)
    pdf.add_page()

    in_code = False
    for raw in md.splitlines():
        line = raw.rstrip()

        # fenced code block: render verbatim in a mono font
        if line.strip().startswith("```"):
            in_code = not in_code
            pdf.ln(2)
            continue
        if in_code:
            pdf.set_font("Courier", size=9)
            pdf.multi_cell(0, 5, _latin1(line))
            continue

        if not line.strip():
            pdf.ln(4)
            continue

        # horizontal rule
        if re.fullmatch(r"\s*([-*_])\1{2,}\s*", line):
            y = pdf.get_y()
            pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
            pdf.ln(4)
            continue

        # heading
        m = re.match(r"\s*(#{1,6})\s+(.*)", line)
        if m:
            size = _HEADER_SIZE[len(m.group(1))]
            pdf.ln(2)
            _write_inline(pdf, m.group(2), size, bold=True)
            pdf.ln(size * 0.5)
            continue

        # bullet list item
        m = re.match(r"\s*[-*+]\s+(.*)", line)
        if m:
            pdf.set_x(pdf.l_margin + 5)
            pdf.set_font("Helvetica", size=11)
            pdf.write(6, "-  ")
            _write_inline(pdf, m.group(1), 11)
            pdf.ln(6)
            continue

        # numbered list item
        m = re.match(r"\s*(\d+)\.\s+(.*)", line)
        if m:
            pdf.set_x(pdf.l_margin + 5)
            pdf.set_font("Helvetica", size=11)
            pdf.write(6, f"{m.group(1)}.  ")
            _write_inline(pdf, m.group(2), 11)
            pdf.ln(6)
            continue

        # blockquote
        m = re.match(r"\s*>\s?(.*)", line)
        if m:
            pdf.set_x(pdf.l_margin + 5)
            _write_inline(pdf, m.group(1), 11, italic=True)
            pdf.ln(6)
            continue

        # table row (basic): drop separator rows, space out the cells
        if line.strip().startswith("|"):
            if re.fullmatch(r"\s*\|?[\s:\-|]+\|?\s*", line):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            _write_inline(pdf, "    ".join(cells), 10)
            pdf.ln(6)
            continue

        # paragraph
        _write_inline(pdf, line, 11)
        pdf.ln(6)

    pdf.output(str(path))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def export_report(markdown_text: str, task: str, fmt: str) -> Path:
    """Write the report in `fmt` ('md'|'txt'|'pdf') and return the saved Path.
    Raises on any I/O or rendering error — the caller reports it."""
    if fmt not in FORMATS:
        raise ValueError(f"Unknown export format: {fmt!r}")

    path = report_dir() / build_filename(task, fmt)
    if fmt == "md":
        path.write_text(markdown_text, encoding="utf-8")
    elif fmt == "txt":
        path.write_text(markdown_to_text(markdown_text), encoding="utf-8")
    elif fmt == "pdf":
        _write_pdf(markdown_text, path)
    return path
