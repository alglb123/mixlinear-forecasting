"""Export 课程汇报完整实验报告.md (with tables & 11 embedded PNG charts) to Word (.docx)."""
import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]


def set_cjk_font(run, font_name='Noto Sans CJK SC', size_pt=None, bold=False, color=None):
    run.font.name = font_name
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.insert(0, rFonts)
    rFonts.set(qn('w:eastAsia'), font_name)
    rFonts.set(qn('w:ascii'), font_name)
    rFonts.set(qn('w:hAnsi'), font_name)
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_formatted_runs(p, text, size_pt=10.5):
    # Handle **bold** and `code` inline spans
    tokens = re.split(r'(\*\*.*?\*\*|`.*?`)', text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith('**') and tok.endswith('**'):
            r = p.add_run(tok[2:-2])
            set_cjk_font(r, size_pt=size_pt, bold=True)
        elif tok.startswith('`') and tok.endswith('`'):
            r = p.add_run(tok[1:-1])
            set_cjk_font(r, font_name='DejaVu Sans Mono', size_pt=size_pt - 0.5, color=RGBColor(0x1B, 0x49, 0x65))
        else:
            # Clean markdown links [label](url) -> label
            clean = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', tok)
            r = p.add_run(clean)
            set_cjk_font(r, size_pt=size_pt)


def style_table(table):
    table.style = 'Table Grid'
    for r_idx, row in enumerate(table.rows):
        for cell in row.cells:
            if r_idx == 0:
                shd = OxmlElement('w:shd')
                shd.set(qn('w:fill'), '1B4965')
                cell._tc.get_or_add_tcPr().append(shd)
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                for r in p.runs:
                    set_cjk_font(
                        r, size_pt=8.5, bold=(r_idx == 0),
                        color=RGBColor(0xFF, 0xFF, 0xFF) if r_idx == 0 else None,
                    )


def md_to_docx(md_path: Path, docx_path: Path):
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    lines = md_path.read_text(encoding='utf-8').splitlines()
    i = 0
    in_code = False
    code_buf = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith('```'):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                p = doc.add_paragraph()
                r = p.add_run('\n'.join(code_buf))
                set_cjk_font(r, font_name='DejaVu Sans Mono', size_pt=8.5, color=RGBColor(0x2B, 0x2D, 0x42))
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        # Image: ![alt](path)
        m_img = re.match(r'^!\[(.*?)\]\((.*?)\)$', stripped)
        if m_img:
            alt, rel = m_img.groups()
            img_path = (md_path.parent / rel).resolve()
            if img_path.is_file():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.add_run().add_picture(str(img_path), width=Inches(6.4))
                if alt:
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    r_cap = p_cap.add_run(alt)
                    set_cjk_font(r_cap, size_pt=9, color=RGBColor(0x55, 0x55, 0x55))
            i += 1
            continue

        # Table block
        if stripped.startswith('|') and i + 1 < len(lines) and re.match(r'^\|[\s:|-]+\|', lines[i + 1].strip()):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows_raw = []
            for idx_t, tl in enumerate(tbl_lines):
                if idx_t == 1:
                    continue
                cells = [c.strip() for c in tl.strip('|').split('|')]
                rows_raw.append(cells)
            if rows_raw:
                ncols = max(len(r) for r in rows_raw)
                tbl = doc.add_table(rows=len(rows_raw), cols=ncols)
                for r_i, row_vals in enumerate(rows_raw):
                    for c_i in range(ncols):
                        val = row_vals[c_i] if c_i < len(row_vals) else ''
                        val = re.sub(r'\*\*(.*?)\*\*', r'\1', val)
                        tbl.cell(r_i, c_i).text = val
                style_table(tbl)
                doc.add_paragraph()
            continue

        # Headings
        if stripped.startswith('# '):
            p = doc.add_heading(level=1)
            r = p.add_run(stripped[2:].strip())
            set_cjk_font(r, size_pt=16, bold=True, color=RGBColor(0x1B, 0x49, 0x65))
        elif stripped.startswith('## '):
            p = doc.add_heading(level=2)
            r = p.add_run(stripped[3:].strip())
            set_cjk_font(r, size_pt=13, bold=True, color=RGBColor(0x1B, 0x49, 0x65))
        elif stripped.startswith('### '):
            p = doc.add_heading(level=3)
            r = p.add_run(stripped[4:].strip())
            set_cjk_font(r, size_pt=11.5, bold=True, color=RGBColor(0x26, 0x46, 0x53))
        elif stripped.startswith('- ') or stripped.startswith('* '):
            p = doc.add_paragraph(style='List Bullet')
            add_formatted_runs(p, stripped[2:].strip(), size_pt=10.5)
        elif re.match(r'^\d+\.\s+', stripped):
            p = doc.add_paragraph(style='List Number')
            add_formatted_runs(p, re.sub(r'^\d+\.\s+', '', stripped), size_pt=10.5)
        elif stripped.startswith('> '):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            add_formatted_runs(p, stripped[2:].strip(), size_pt=10)
        else:
            p = doc.add_paragraph()
            add_formatted_runs(p, stripped, size_pt=10.5)
        i += 1

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))
    print(f'[Exported] {docx_path} ({docx_path.stat().st_size} bytes)')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--md', type=Path, default=ROOT / '课程汇报完整实验报告.md')
    p.add_argument('--docx', type=Path, default=ROOT / '课程汇报完整实验报告.docx')
    args = p.parse_args()
    md_to_docx(args.md, args.docx)
