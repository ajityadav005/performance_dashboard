"""
factsheet.py
─────────────────────────────────────────────────────────────────────
PDF factsheets (INTERNAL USE) for the Portfolio Analytics Dashboard.
Charts are drawn with matplotlib (print-ready); the dashboard itself keeps Plotly.

Each portfolio gets 2 A4 pages:
  Page 1 — header, key numbers vs benchmark, chance of hitting return targets,
           trailing returns / volatility / max drawdown, growth of ₹100
  Page 2 — calendar-year returns, how the portfolio did in the benchmark's 5 worst
           falls, Monte Carlo VaR / CVaR for every holding period, notes
─────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import io
import re
import textwrap
import zipfile
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import matplotlib.dates as mdates                     # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.ticker import FuncFormatter          # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

import analytics as A                                 # noqa: E402
from logger import get_logger                         # noqa: E402

log = get_logger(__name__)

# ── Look ─────────────────────────────────────────────────────────────
NAVY = '#1F3A5F'
PORT = '#0B6E99'
BENCH = '#9AA5B1'
TEXT = '#1F2933'
MUTED = '#616E7C'
GRID = '#E4E7EB'
NEG = '#C0392B'
POS = '#1E7B4F'
A4 = (8.27, 11.69)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8,
    'axes.edgecolor': GRID,
    'axes.labelcolor': MUTED,
    'xtick.color': MUTED,
    'ytick.color': MUTED,
    'axes.titleweight': 'bold',
    'axes.titlesize': 9.5,
    'axes.titlecolor': NAVY,
    'axes.titlelocation': 'left',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
})

_pct = FuncFormatter(lambda v, _: f"{v:.0%}" if abs(v) >= 0.1 or v == 0 else f"{v:.1%}")


def _fp(v, signed=True, dec=2):
    """Percent text, '—' for missing."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '—'
    if signed and abs(v) < 5e-5:
        return f"{0:.{dec}%}"
    return f"{v:+.{dec}%}" if signed else f"{v:.{dec}%}"


def _fv(v, dec=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '—'
    return f"{v:.{dec}f}"


def _safe_name(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9 ._-]+', '', name).strip().replace(' ', '_') or 'portfolio'


def _combined_name(portfolios: list, max_len: int = 100) -> str:
    """'MSSP_ECIP_SIP' in the order shown; long lists end with '_and_N_more' to keep file names short."""
    names = [_safe_name(p['name']) for p in portfolios]
    out = []
    for i, nm in enumerate(names):
        if out and len('_'.join(out + [nm])) > max_len:
            return '_'.join(out) + f"_and_{len(names) - i}_more"
        out.append(nm)
    return '_'.join(out)


# ── Small drawing helpers ────────────────────────────────────────────
def _table(ax, header, rows, col_widths=None, first_col_align='left', fontsize=7.6,
           row_h=None, highlight_rows=(), color_fn=None):
    """Clean table drawn with text: header row, light separators, no boxes."""
    ax.axis('off')
    n_cols = len(header)
    if col_widths is None:
        col_widths = [1 / n_cols] * n_cols
    xs = np.concatenate([[0], np.cumsum(col_widths)])[:-1]
    n_rows = len(rows) + 1
    rh = row_h or 1 / n_rows
    y = 1 - rh / 2
    for j, h in enumerate(header):
        x = xs[j] + (0.005 if j == 0 and first_col_align == 'left' else col_widths[j] - 0.005)
        ax.text(x, y, h, ha='left' if (j == 0 and first_col_align == 'left') else 'right', va='center',
                fontsize=fontsize, fontweight='bold', color=NAVY, transform=ax.transAxes)
    ax.plot([0, 1], [1 - rh, 1 - rh], color=NAVY, lw=0.8, transform=ax.transAxes, clip_on=False)
    for i, row in enumerate(rows):
        y = 1 - rh * (i + 1.5)
        if i in highlight_rows:
            ax.add_patch(plt.Rectangle((0, 1 - rh * (i + 2)), 1, rh, transform=ax.transAxes,
                                       color='#F2F5F8', zorder=0, lw=0))
        for j, cell in enumerate(row):
            left = j == 0 and first_col_align == 'left'
            x = xs[j] + (0.005 if left else col_widths[j] - 0.005)
            col = color_fn(i, j, cell) if color_fn else TEXT
            ax.text(x, y, cell, ha='left' if left else 'right', va='center', fontsize=fontsize,
                    color=col, transform=ax.transAxes)
        ax.plot([0, 1], [1 - rh * (i + 2)] * 2, color=GRID, lw=0.5, transform=ax.transAxes, clip_on=False)


def _group_labels(ax, groups):
    """groups = [(x0, x1, label), …] in axes fractions: a bold label with a line over those columns."""
    for x0, x1, lbl in groups:
        ax.text((x0 + x1) / 2, 1.10, lbl, ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=NAVY,
                transform=ax.transAxes)
        ax.plot([x0 + 0.01, x1 - 0.005], [1.08, 1.08], color=NAVY, lw=0.5, transform=ax.transAxes, clip_on=False)


def _neg_red(i, j, cell):
    return NEG if j > 0 and isinstance(cell, str) and cell.startswith('-') else TEXT


def _note(fig, y, text, width=150):
    fig.text(0.06, y, '\n'.join(textwrap.wrap(text, width)), fontsize=6.3, color=MUTED, va='top',
             linespacing=1.35)


def _section(fig, y, text):
    fig.text(0.06, y, text, fontsize=10, fontweight='bold', color=NAVY)
    fig.add_artist(plt.Line2D([0.06, 0.94], [y - 0.006, y - 0.006], color=NAVY, lw=0.6))


def _header(fig, title, subtitle_lines, page_no, total_pages):
    fig.add_artist(plt.Rectangle((0, 0.935), 1, 0.065, color=NAVY, transform=fig.transFigure, zorder=0))
    fig.text(0.06, 0.968, title, fontsize=15, fontweight='bold', color='white', va='center')
    fig.text(0.94, 0.975, 'INTERNAL USE ONLY', fontsize=7.5, fontweight='bold', color='#FFD166',
             ha='right', va='center')
    fig.text(0.94, 0.957, f'Page {page_no} of {total_pages}', fontsize=7, color='#D9E2EC', ha='right', va='center')
    for k, line in enumerate(subtitle_lines):
        fig.text(0.06, 0.918 - k * 0.016, line, fontsize=7.6, color=MUTED, va='center')


def _footer(fig, generated):
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.035, 0.035], color=GRID, lw=0.6))
    fig.text(0.06, 0.022, 'Internal use only — not for distribution to clients or the public. '
             'Past performance does not indicate future results.', fontsize=6.3, color=MUTED)


# ── Data for one portfolio ───────────────────────────────────────────
def _collect(p: dict, ctx: dict) -> dict:
    nav, nav_full = p['nav'].dropna(), p['nav_full'].dropna()
    bench = ctx.get('bench')
    bench_full = ctx.get('bench_full')
    af, rf_c, rf_s, conf = ctx['ann_factor'], ctx['rf_const'], ctx['rf_series'], ctx['conf']
    end = nav.index.max()
    tol = ctx.get('tolerance_days', 7)

    d = {
        'm': A.compute_metrics(nav, af, rf_c, rf_s),
        'si': A.since_inception_cagr(nav_full, end),
        'trail': A.trailing_stats(nav_full, end, af, tol),
        'var_mc': A.monte_carlo_var(nav, af, conf, block='auto'),
        'end': end,
    }
    # Benchmark over the SAME dates as this portfolio (like-for-like)
    b = bench.dropna() if bench is not None else None
    if b is not None:
        b = b[(b.index >= nav.index.min()) & (b.index <= end)]
    if b is not None and len(b) > 2:
        incep = nav_full.index.min()
        bf = bench_full.dropna()
        bf = bf[bf.index >= incep]                 # benchmark "since inception" = since the portfolio's inception
        d.update({
            'bench_win': b,
            'bm': A.compute_metrics(b, af, rf_c, rf_s),
            'bsi': A.since_inception_cagr(bf, end),
            'rel': A.benchmark_metrics(nav, b, af, rf_c, rf_s),
            'btrail': A.trailing_stats(bf, end, af, tol),
            'bvar_mc': A.monte_carlo_var(b, af, conf, block='auto'),
            'dd_cmp': A.benchmark_drawdown_comparison(b, {'p': nav}, n=5),
        })
    # Chance of hitting return targets (rolling 12-month returns: historical + Monte Carlo)
    rt, et = ctx.get('ret_target', 0.15), ctx.get('ex_target', 0.02)
    o = A.target_outcomes(nav, b if b is not None and len(b) > 2 else None, af, months=12)
    d['tgt'] = A.target_probabilities(o, rt, et)
    if b is not None and len(b) > 2:
        d['btgt'] = A.target_probabilities(A.target_outcomes(b, None, af, months=12), rt, et)
    return d


def _calendar_returns(nav: pd.Series) -> pd.Series:
    nav = nav.dropna()
    nav = nav[nav > 0]
    if nav.empty:
        return pd.Series(dtype=float)
    ye = nav.resample('YE').last()
    prev = ye.shift(1)
    prev.iloc[0] = nav.iloc[0]
    r = ye / prev - 1
    r.index = r.index.year
    return r


# ── Pages ────────────────────────────────────────────────────────────
def _page1(fig, p, ctx, d, generated):
    name, bname, has_b = p['name'], ctx.get('bench_name'), 'bm' in d
    m = d['m']
    period = (f"{m['start_date']:%d %b %Y} – {m['end_date']:%d %b %Y} ({m['years']:.1f} yrs)"
              if m else '—')
    incep = p['nav_full'].dropna().index.min()
    _header(fig, name, [
        f"Benchmark: {bname if has_b else 'none selected'}   ·   Period: {period}   ·   "
        f"Inception (first NAV in file): {incep:%d %b %Y}",
        f"Risk-free rate: {ctx['rf_desc']}   ·   Data: {ctx['freq_label']}",
    ], 1, 2)

    # Key numbers (two tables)
    _section(fig, 0.868, 'Key numbers')
    ax1 = fig.add_axes([0.06, 0.715, 0.42, 0.140])
    rows = []
    bm = d.get('bm', {})
    for lbl, key, kind in [('CAGR (period)', 'cagr', 'p'), ('CAGR since inception', None, 'p'),
                           ('Annual volatility', 'ann_std', 'u'), ('Sharpe ratio', 'sharpe', 'v'),
                           ('Sortino ratio', 'sortino', 'v'), ('Max drawdown', 'max_dd', 'p'),
                           ('Calmar ratio', 'calmar', 'v')]:
        if key is None:
            pv, bv = d['si'], d.get('bsi')
        else:
            pv, bv = (m or {}).get(key), bm.get(key) if bm else None
        f = (lambda v: _fp(v)) if kind == 'p' else (lambda v: _fp(v, signed=False)) if kind == 'u' else _fv
        rows.append([lbl, f(pv)] + ([f(bv)] if has_b else []))
    _table(ax1, ['Metric', 'Portfolio'] + (['Benchmark'] if has_b else []), rows,
           [0.48, 0.26, 0.26] if has_b else [0.6, 0.4], color_fn=_neg_red)

    if has_b and d.get('rel'):
        r = d['rel']
        ax2 = fig.add_axes([0.54, 0.715, 0.40, 0.140])
        up, dn = r.get('up_capture', np.nan), r.get('down_capture', np.nan)
        cap = ('n/m' if pd.notna(dn) and dn <= 0 else _fv(up / dn)) if pd.notna(up) and pd.notna(dn) else '—'
        rows2 = [['Excess return vs benchmark', _fp(r['excess'])], ['Beta', _fv(r['beta'])],
                 ['Tracking error', _fp(r['te'], signed=False)], ['Information ratio', _fv(r['ir'])],
                 ['Capture ratio (up ÷ down)', cap]]
        _table(ax2, ['vs Benchmark', 'Value'], rows2, [0.68, 0.32], color_fn=_neg_red)

    # Chance of hitting return targets
    rt, et = ctx.get('ret_target', 0.15), ctx.get('ex_target', 0.02)
    _section(fig, 0.688, 'Chance of hitting return targets (rolling 12-month returns)')
    ax5 = fig.add_axes([0.06, 0.598, 0.88, 0.064])
    t5, bt5 = d.get('tgt', {}), d.get('btgt')

    def _g(src, m, k):
        return (src or {}).get(m, {}).get(k, np.nan)
    pct_u = lambda v: _fp(v, signed=False)
    rows5 = [[f'P(12M return > {rt:.2%})', pct_u(_g(t5, 'hist', 'p_ret')), pct_u(_g(t5, 'mc', 'p_ret'))]
             + ([pct_u(_g(bt5, 'hist', 'p_ret')), pct_u(_g(bt5, 'mc', 'p_ret'))] if has_b else [])]
    if has_b:
        rows5 += [[f'P(excess over benchmark > {et:.2%})', pct_u(_g(t5, 'hist', 'p_excess')),
                   pct_u(_g(t5, 'mc', 'p_excess')), '—', '—'],
                  [f'Avg 12M return when excess > {et:.2%}', _fp(_g(t5, 'hist', 'avg_ret_when_excess')),
                   _fp(_g(t5, 'mc', 'avg_ret_when_excess')), '—', '—']]
    _table(ax5, ['', 'Historical', 'Monte Carlo'] + (['Historical', 'Monte Carlo'] if has_b else []), rows5,
           [0.36, 0.16, 0.16, 0.16, 0.16] if has_b else [0.5, 0.25, 0.25], color_fn=_neg_red, fontsize=7.2)
    _group_labels(ax5, [(0.36, 0.68, 'Portfolio')] + ([(0.68, 1.0, 'Benchmark')] if has_b else []))
    _note(fig, 0.590, 'Historical = actual 12-month windows starting on every date in the data. Monte Carlo = '
          '10,000 simulated 12-month periods built from blocks of real consecutive months '
          '(portfolio and benchmark months drawn together). Excess = portfolio − benchmark 12-month return.')

    # Trailing: return, volatility, max drawdown
    _section(fig, 0.555, 'Trailing returns, volatility and maximum drawdown')
    labels = [k for k, _ in A.TRAILING]
    short = {'Since Inception': 'Since Inc.'}
    ax3 = fig.add_axes([0.06, 0.368, 0.88, 0.175])
    rows3, hl = [], []
    t, bt = d['trail'], d.get('btrail')
    for stat, title, signed in (('ret', 'Return', True), ('vol', 'Volatility', False), ('mdd', 'Max drawdown', True)):
        rows3.append([f'{title} — Portfolio'] + [_fp(t[k][stat], signed) for k in labels])
        if bt:
            rows3.append([f'{title} — Benchmark'] + [_fp(bt[k][stat], signed) for k in labels])
            hl.append(len(rows3) - 1)
    _table(ax3, ['As of ' + f"{d['end']:%d %b %Y}"] + [short.get(k, k) for k in labels], rows3,
           [0.24] + [0.76 / len(labels)] * len(labels), highlight_rows=hl, color_fn=_neg_red, fontsize=7.2)
    _note(fig, 0.360, 'Returns over 1 year are annualised (CAGR). Volatility here uses every NAV in the period '
          '(short periods have too few months) and is annualised. Max drawdown is the '
          'deepest fall within each period. Since Inc. starts at the first NAV in the file. — = not enough history.')

    # Growth of ₹100
    _section(fig, 0.318, 'Growth of ₹100')
    ax4 = fig.add_axes([0.08, 0.062, 0.86, 0.238])
    nav = p['nav'].dropna()
    g = nav / nav.iloc[0] * 100
    ax4.plot(g.index, g.values, color=PORT, lw=1.6, label=name)
    if has_b:
        b = d['bench_win']
        if len(b):
            gb = b / b.iloc[0] * 100
            ax4.plot(gb.index, gb.values, color=BENCH, lw=1.3, ls='--', label=bname)
    ax4.annotate(f"₹{g.iloc[-1]:,.0f}", (g.index[-1], g.iloc[-1]), xytext=(4, 0), textcoords='offset points',
                 fontsize=7, color=PORT, va='center', fontweight='bold')
    ax4.grid(axis='y', color=GRID, lw=0.6)
    ax4.legend(frameon=False, loc='upper left', fontsize=7.5)
    ax4.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax4.set_ylabel('Value of ₹100 invested at the start')
    _footer(fig, generated)


def _page2(fig, p, ctx, d, generated):
    name, bname, has_b = p['name'], ctx.get('bench_name'), 'bm' in d
    _header(fig, name, [f"Benchmark: {bname if has_b else 'none selected'}   ·   "
                        f"Risk-free rate: {ctx['rf_desc']}   ·   Data: {ctx['freq_label']}"], 2, 2)

    # Calendar-year returns (clean grouped bars)
    _section(fig, 0.880, 'Calendar-year returns')
    ax1 = fig.add_axes([0.08, 0.705, 0.86, 0.155])
    pr = _calendar_returns(p['nav'])
    br = _calendar_returns(d['bench_win']) if has_b else pd.Series(dtype=float)
    years = sorted(set(pr.index) | set(br.index))
    x = np.arange(len(years))
    w = 0.38 if has_b else 0.6
    pv = [pr.get(y, np.nan) for y in years]
    ax1.bar(x - (w / 2 if has_b else 0), pv, w, color=PORT, label=name, zorder=3)
    if has_b:
        bv = [br.get(y, np.nan) for y in years]
        ax1.bar(x + w / 2, bv, w, color=BENCH, label=bname, zorder=3)
    if len(years) <= 16:
        for xi, v in zip(x, pv):
            if pd.notna(v):
                ax1.text(xi - (w / 2 if has_b else 0), v + (0.006 if v >= 0 else -0.006), f"{v:.0%}",
                         ha='center', va='bottom' if v >= 0 else 'top', fontsize=6, color=PORT)
    ax1.axhline(0, color=MUTED, lw=0.6)
    ax1.set_xticks(x, [str(y) for y in years], fontsize=7)
    ax1.yaxis.set_major_formatter(_pct)
    ax1.grid(axis='y', color=GRID, lw=0.6, zorder=0)
    ax1.legend(frameon=False, fontsize=7.5, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2,
               borderaxespad=0.2)
    lo, hi = ax1.get_ylim()
    ax1.set_ylim(lo, hi + (hi - lo) * 0.08)        # headroom for value labels
    _note(fig, 0.672, 'First and last years can be partial (they start / end at the dates in the dashboard filters).')

    # How the portfolio did in the benchmark's 5 worst falls (same as the dashboard's Drawdown tab)
    _section(fig, 0.640, f"How {name} did in the benchmark's 5 worst falls")
    eps = d.get('dd_cmp') or []
    if not has_b or not eps:
        fig.text(0.06, 0.612, 'No benchmark selected, or the benchmark had no falls in these dates.',
                 fontsize=7.6, color=MUTED)
    else:
        labels = [f"#{k + 1}\n{e['peak']:%b %Y} → {e['trough']:%b %Y}" for k, e in enumerate(eps)]
        bf = [e['bench_fall'] for e in eps]
        pf = [e['ports']['p']['fall'] for e in eps]
        ax2 = fig.add_axes([0.08, 0.478, 0.86, 0.138])
        x = np.arange(len(eps))
        w = 0.38
        ax2.bar(x - w / 2, bf, w, color=BENCH, label=f'{bname} (benchmark)', zorder=3)
        ax2.bar(x + w / 2, pf, w, color=PORT, label=name, zorder=3)
        for xi, v in zip(x - w / 2, bf):
            ax2.annotate(f"{v:.1%}", (xi, v), xytext=(0, -2), textcoords='offset points', ha='center',
                         va='top', fontsize=6, color=MUTED)
        for xi, v in zip(x + w / 2, pf):
            if pd.notna(v):
                ax2.annotate(f"{v:.1%}", (xi, v), xytext=(0, -2 if v < 0 else 2), textcoords='offset points',
                             ha='center', va='top' if v < 0 else 'bottom', fontsize=6, color=PORT)
        ax2.axhline(0, color=MUTED, lw=0.6)
        ax2.set_xticks(x, labels, fontsize=6.8)
        ax2.yaxis.set_major_formatter(_pct)
        ax2.grid(axis='y', color=GRID, lw=0.6, zorder=0)
        lo, hi = ax2.get_ylim()
        ax2.set_ylim(lo - (hi - lo) * 0.12, max(hi, 0) + (hi - lo) * 0.05)
        ax2.legend(frameon=False, fontsize=7.2, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2,
                   borderaxespad=0.2)

        def _days(v):
            if v is None:
                return 'Not recovered'
            return '—' if isinstance(v, float) and np.isnan(v) else f"{int(v):,}"
        rows = []
        for k, e in enumerate(eps):
            pfk = e['ports']['p']['fall']
            rows.append([f"#{k + 1}", f"{e['peak']:%d %b %Y}", f"{e['trough']:%d %b %Y}", _fp(e['bench_fall']),
                         _fp(pfk), _fp(pfk - e['bench_fall']) if pd.notna(pfk) else '—',
                         _days(e['bench_days']), _days(e['ports']['p']['days'])])

        def _clr(i, j, cell):
            if j == 5 and cell not in ('—',):
                return POS if not cell.startswith('-') else NEG
            return _neg_red(i, j, cell)
        ax3 = fig.add_axes([0.06, 0.318, 0.88, 0.105])
        _table(ax3, ['Fall', 'Benchmark peak', 'Benchmark low', 'Benchmark', 'Portfolio', 'Difference',
                     'Days to recover · Bench', 'Portfolio'], rows,
               [0.06, 0.14, 0.14, 0.11, 0.11, 0.11, 0.20, 0.13], color_fn=_clr, fontsize=7)
        _note(fig, 0.310, "Portfolio = its return over the same peak → low dates as the benchmark. Difference "
              "above 0 (green) = fell less than the benchmark. Days to recover are counted from the benchmark's "
              "low until each is back at its level on the peak date.")

    # VaR / CVaR — Monte Carlo, every holding period (same as the dashboard's VaR & CVaR tab)
    conf = ctx['conf']
    _section(fig, 0.268, 'Value at Risk (VaR) and Conditional VaR (CVaR) — Monte Carlo')
    hs = [h for h in A.HORIZON_MONTHS if h in d['var_mc'].get('res', {})]
    vmc, bmc = d['var_mc'].get('res', {}), (d.get('bvar_mc') or {}).get('res', {})
    if not hs:
        fig.text(0.06, 0.240, f'Not enough history: VaR needs at least {A.MIN_VAR_OBS} monthly returns.',
                 fontsize=7.6, color=MUTED)
    else:
        rows4 = []
        for h in hs:
            row = [f'{h} month' + ('s' if h > 1 else ''), _fp(vmc[h]['var']), _fp(vmc[h]['cvar'])]
            if has_b:
                row += [_fp(bmc.get(h, {}).get('var', np.nan)), _fp(bmc.get(h, {}).get('cvar', np.nan))]
            rows4.append(row)
        ax4 = fig.add_axes([0.06, 0.128, 0.44, 0.100])
        _table(ax4, ['Holding period', 'VaR', 'CVaR'] + (['VaR', 'CVaR'] if has_b else []), rows4,
               [0.28, 0.18, 0.18, 0.18, 0.18] if has_b else [0.4, 0.3, 0.3], color_fn=_neg_red, fontsize=7)
        _group_labels(ax4, [(0.28, 0.64, 'Portfolio')] + ([(0.64, 1.0, 'Benchmark')] if has_b else []))

        # Chart: solid bar = VaR, faded bar = CVaR (as in the dashboard)
        ax5 = fig.add_axes([0.58, 0.140, 0.36, 0.098])
        x = np.arange(len(hs))
        w = 0.36 if has_b else 0.55
        off = -w / 2 if has_b else 0
        ax5.bar(x + off, [vmc[h]['cvar'] for h in hs], w, color=PORT, alpha=0.3, zorder=2)
        ax5.bar(x + off, [vmc[h]['var'] for h in hs], w, color=PORT, zorder=3, label=f'{name}')
        if has_b:
            ax5.bar(x + w / 2, [bmc.get(h, {}).get('cvar', np.nan) for h in hs], w, color=BENCH, alpha=0.35,
                    zorder=2)
            ax5.bar(x + w / 2, [bmc.get(h, {}).get('var', np.nan) for h in hs], w, color=BENCH, zorder=3,
                    label=bname)
        ax5.axhline(0, color=MUTED, lw=0.6)
        ax5.set_xticks(x, [f'{h}M' for h in hs], fontsize=6.8)
        ax5.yaxis.set_major_formatter(_pct)
        ax5.tick_params(axis='y', labelsize=6.5)
        ax5.grid(axis='y', color=GRID, lw=0.6, zorder=0)
        ax5.legend(frameon=False, fontsize=6.5, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2,
                   borderaxespad=0.1)

        _note(fig, 0.112,
              f"VaR ({conf:.0%}): the return a bad period is unlikely to fall below. "
              f"CVaR ({conf:.0%}): the average return of the worst {1 - conf:.0%} of periods — how bad it gets "
              "when it goes wrong.")

    _footer(fig, generated)


# ── Public API ───────────────────────────────────────────────────────
def _one_pdf(pages: list, ctx: dict, generated: str, title: str = '') -> bytes:
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        for p in pages:
            d = _collect(p, ctx)
            for draw in (_page1, _page2):
                fig = plt.figure(figsize=A4)
                draw(fig, p, ctx, d, generated)
                pdf.savefig(fig)
                plt.close(fig)
        info = pdf.infodict()
        info['Title'] = (title or 'Portfolio factsheets') + ' — internal use only'
        info['Creator'] = 'Portfolio Analytics Dashboard'
    return buf.getvalue()


def build_factsheets(portfolios: list, ctx: dict, mode: str = 'single') -> tuple[bytes, str, str]:
    """
    portfolios: [{'name', 'nav' (filtered dates), 'nav_full' (whole file)}, …]
    ctx: bench, bench_full, bench_name, ann_factor, freq_label, rf_const, rf_series, rf_desc, conf, tolerance_days
    mode: 'single' → one PDF with all portfolios; 'zip' → ZIP with one PDF each.
    Returns (bytes, file name, mime type).
    """
    generated = datetime.now().strftime('%d %b %Y %H:%M')
    stamp = datetime.now().strftime('%Y%m%d')
    log.info("build_factsheets: %d portfolios, mode=%s", len(portfolios), mode)
    names = _combined_name(portfolios)
    title = 'Factsheet: ' + ', '.join(p['name'] for p in portfolios)
    if len(portfolios) == 1 or mode != 'zip':
        # one PDF: Factsheet_<first>_<second>_…_<date>.pdf
        return (_one_pdf(portfolios, ctx, generated, title), f"Factsheet_{names}_{stamp}.pdf", 'application/pdf')
    # ZIP: one PDF per portfolio inside Factsheets_<first>_<second>_…_<date>.zip
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in portfolios:
            z.writestr(f"Factsheet_{_safe_name(p['name'])}_{stamp}.pdf",
                       _one_pdf([p], ctx, generated, 'Factsheet: ' + p['name']))
    return buf.getvalue(), f"Factsheets_{names}_{stamp}.zip", 'application/zip'
