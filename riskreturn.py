"""
riskreturn.py
─────────────────────────────────────────────────────────────────────
"Risk Return Profile of Multi-Act Schemes" — Word (.docx) export in the
same layout as the team's existing document.

For every scheme: statistics from the scheme's FIRST NAV (inception) to the
end date chosen in the dashboard, and the benchmark over EXACTLY the same
months, side by side.
─────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import io
from datetime import datetime

import numpy as np
import pandas as pd

import analytics as A
from logger import get_logger

log = get_logger(__name__)


# ═════════════════════════════════════════════════════════════════════
# CALCULATIONS
# ═════════════════════════════════════════════════════════════════════

def scheme_stats(nav_full: pd.Series, bench_full: pd.Series | None, end_date, ann_factor: int,
                 rf_const: float, rf_series: pd.Series | None) -> dict:
    """
    Statistics for one scheme from its first NAV (inception) to end_date, and for the benchmark over
    the same dates. Uses the dashboard's own functions (analytics.compute_metrics / benchmark_metrics),
    so the Word report and the Performance tab always agree.
    Returns {'start', 'scheme': {...}, 'bench': {...} or None}.
    """
    nav = nav_full.dropna()
    nav = nav[(nav > 0) & (nav.index <= end_date)]
    if len(nav) < 3:
        return {}
    start = nav.index[0]
    sc = A.compute_metrics(nav, ann_factor, rf_const, rf_series)
    if not sc:
        return {}
    out = {'start': start, 'scheme': sc, 'bench': None}

    if bench_full is not None:
        b = bench_full.dropna()
        b = b[(b > 0) & (b.index <= end_date)]
        # benchmark from the scheme's start: last benchmark level on or before the scheme's first NAV
        before = b[b.index <= start]
        b = b[b.index >= (before.index[-1] if len(before) else start)]
        if len(b) >= 3:
            bm = A.compute_metrics(b, ann_factor, rf_const, rf_series)
            rel = A.benchmark_metrics(nav, b, ann_factor, rf_const, rf_series)
            sc.update({k: rel.get(k, np.nan) for k in ('alpha', 'te', 'ir', 'treynor', 'beta')})
            out['bench'] = bm or None
    return out


# ═════════════════════════════════════════════════════════════════════
# WORD DOCUMENT
# ═════════════════════════════════════════════════════════════════════

ROWS = [
    # (label, key, kind, shown for benchmark?)
    ('Start Date', 'start', 'date', False),
    ('CAGR', 'cagr', 'pct', True),
    ('Avg Monthly Return', 'avg_period_ret', 'pct', True),
    ('Standard Deviation', 'ann_std', 'pct', True),
    ('Worst Month', 'worst_period', 'pct', True),
    ('Best Month', 'best_period', 'pct', True),
    ('Worst Drawdown', 'max_dd', 'pct', True),
    ("Jensen's Alpha", 'alpha', 'pct', False),
    ('Sharpe Ratio', 'sharpe', 'num', True),
    ('Tracking Error', 'te', 'num', False),
    ('Information Ratio', 'ir', 'num', False),
    ('Sortino Ratio', 'sortino', 'num', False),
    ('Treynor Ratio', 'treynor', 'num', False),
    ('Skewness', 'skew', 'num', True),
    ('Kurtosis', 'kurt', 'num', True),
]


def _fmt(v, kind):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '-'
    if kind == 'pct':
        return f"{v * 100:.1f}%"
    return f"{v:.2f}"


def _set_cell_borders(cell, **edges):
    """edges: left/right/top/bottom = (size_eighths_pt, color)."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn('w:tcBorders'))
    if borders is None:
        borders = OxmlElement('w:tcBorders')
        tcPr.append(borders)
    for edge, (sz, color) in edges.items():
        el = OxmlElement(f'w:{edge}')
        el.set(qn('w:val'), 'single')
        el.set(qn('w:sz'), str(sz))
        el.set(qn('w:space'), '0')
        el.set(qn('w:color'), color)
        borders.append(el)


def _cell_text(cell, text, bold=False, size=9, align='center'):
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
    cell.text = ''
    p = cell.paragraphs[0]
    p.alignment = {'center': WD_ALIGN_PARAGRAPH.CENTER, 'left': WD_ALIGN_PARAGRAPH.LEFT}[align]
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = 'Calibri'
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def build_risk_return_docx(schemes: list, bench_name: str, end_date, ann_factor: int,
                           rf_const: float, rf_series: pd.Series | None, rf_desc: str,
                           author: str = 'Quants team') -> tuple[bytes, str]:
    """
    schemes: [{'name': ..., 'nav_full': Series (whole file), 'bench_full': Series or None}, …]
    Returns (docx bytes, file name).
    """
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, Cm, RGBColor, Inches

    end_date = pd.Timestamp(end_date)
    as_on = end_date.strftime('%B %Y')
    stats = []
    for s in schemes:
        st_ = scheme_stats(s['nav_full'], s.get('bench_full'), end_date, ann_factor, rf_const, rf_series)
        if st_:
            stats.append((s['name'], st_))
    log.info("build_risk_return_docx: %d schemes, as on %s", len(stats), as_on)

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)            # A4 portrait, like the original
    sec.left_margin = sec.right_margin = Inches(0.7)
    sec.top_margin = sec.bottom_margin = Inches(0.9)

    normal = doc.styles['Normal']
    normal.font.name = 'Calibri'
    normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn('w:eastAsia'), 'Calibri')

    # Title with a bottom rule, then "Quants team, <date>"
    t = doc.add_paragraph()
    r = t.add_run('Risk Return Profile of Multi-Act Schemes')
    r.font.size = Pt(26)
    r.font.name = 'Calibri Light'
    t.paragraph_format.space_after = Pt(2)
    pPr = t._p.get_or_add_pPr()
    pbdr = OxmlElement('w:pBdr')
    bottom = OxmlElement('w:bottom')
    for k, v in (('w:val', 'single'), ('w:sz', '12'), ('w:space', '1'), ('w:color', '000000')):
        bottom.set(qn(k), v)
    pbdr.append(bottom)
    pPr.append(pbdr)

    sub = doc.add_paragraph()
    r = sub.add_run(f"{author}, {datetime.now().strftime('%d %B %Y')}")
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(0x76, 0x76, 0x76)
    rPr = r._r.get_or_add_rPr()
    sp = OxmlElement('w:spacing')
    sp.set(qn('w:val'), '15')
    rPr.append(sp)
    sub.paragraph_format.space_after = Pt(10)

    doc.add_paragraph('In the following table we have compared various Multi-Act schemes against their '
                      'benchmarks using different statistical parameters.')
    doc.add_paragraph(f'Data used: Since inception of each scheme till {as_on}.')

    # Tables: up to 5 schemes (10 data columns) per table, like the original
    for chunk_start in range(0, len(stats), 5):
        chunk = stats[chunk_start:chunk_start + 5]
        n_cols = 1 + 2 * len(chunk)
        tbl = doc.add_table(rows=1 + len(ROWS), cols=n_cols)
        tbl.style = 'Table Grid'
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        first_w, col_w = Inches(1.25), Inches(0.555)
        for i, col in enumerate(tbl.columns):
            for cell in col.cells:
                cell.width = first_w if i == 0 else col_w

        # Header
        _cell_text(tbl.cell(0, 0), 'Statistical Ratios', bold=True)
        for j, (name, _) in enumerate(chunk):
            _cell_text(tbl.cell(0, 1 + 2 * j), name, bold=True)
            _cell_text(tbl.cell(0, 2 + 2 * j), bench_name or 'Benchmark', bold=True)

        # Body
        for i, (label, key, kind, for_bench) in enumerate(ROWS, start=1):
            _cell_text(tbl.cell(i, 0), label)
            for j, (name, st_) in enumerate(chunk):
                pc, bc = tbl.cell(i, 1 + 2 * j), tbl.cell(i, 2 + 2 * j)
                if kind == 'date':
                    merged = pc.merge(bc)
                    _cell_text(merged, st_['start'].strftime('%b-%y'))
                    continue
                _cell_text(pc, _fmt(st_['scheme'].get(key), kind))
                bval = st_['bench'].get(key) if (for_bench and st_['bench']) else None
                _cell_text(bc, _fmt(bval, kind) if for_bench and st_['bench'] else '-')

        # Thicker lines after the label column and after each scheme/benchmark pair
        for row in tbl.rows:
            cells = row.cells
            _set_cell_borders(cells[0], right=(12, '000000'))
            for j in range(len(chunk)):
                _set_cell_borders(cells[2 + 2 * j] if 2 + 2 * j < len(cells) else cells[-1], right=(12, '000000'))
        for c in tbl.rows[0].cells:
            _set_cell_borders(c, bottom=(12, '000000'))

        doc.add_paragraph()

    # Notes
    note = doc.add_paragraph()
    r = note.add_run(
        f"Notes: Each scheme runs from its first NAV to {end_date:%d %b %Y}; its benchmark column covers the same "
        "dates. CAGR = (End NAV ÷ Start NAV) ^ (365 ÷ days) − 1. Worst drawdown uses every NAV. All other figures "
        "use month-end returns: standard deviation and tracking error = STDEV × √12 (tracking error shown as a "
        "decimal, e.g. 0.07 = 7%). Sharpe = ((1 + average monthly excess return) ^ 12 − 1) ÷ (STDEV of monthly excess "
        "returns × √12), where excess = return − risk-free. Sortino = same top ÷ downside deviation (excess returns "
        "below 0, over all months, × √12). Information ratio = ((1 + average monthly (scheme − benchmark)) ^ 12 − 1) "
        "÷ tracking error. Treynor = same top as Sharpe ÷ beta (slope of scheme on benchmark monthly returns). "
        "Jensen's alpha = intercept of a regression of monthly scheme excess returns on benchmark excess returns, "
        "using each month's risk-free rate, annualised as (1 + alpha) ^ 12 − 1. Skewness = SKEW ÷ √12; "
        f"kurtosis = excess KURT ÷ 12. Risk-free: {rf_desc}, monthly rate = annual ÷ 12. Internal use only."
    )
    r.font.size = Pt(8)
    r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)

    buf = io.BytesIO()
    doc.save(buf)
    fname = f"Risk_Return_Profile_of_Multi-Act_Schemes_as_on_{end_date:%B}_{end_date:%Y}.docx"
    return buf.getvalue(), fname
