"""
app_final_updated.py
─────────────────────────────────────────────────────────────────────
Portfolio Analytics Dashboard — Streamlit application.

Logging strategy
────────────────
• Every logical boundary (data load, metric computation, chart render,
  tab entry, error path) emits a structured log record via get_logger().
• DEBUG  : fine-grained internal state (slice sizes, loop counters …)
• INFO   : normal lifecycle events (file loaded, tab rendered …)
• WARNING: recoverable issues (empty series, bad date range …)
• ERROR  : caught exceptions that prevent a section from rendering
• All records go to stdout AND logs/portfolio_analytics.log (rotating,
  5 MB cap, 3 backups) via logger.py.
─────────────────────────────────────────────────────────────────────
"""

import io
import re
import json
import hashlib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde

# ── Internal ──────────────────────────────────────────────────────────
from logger import get_logger
import analytics as A

A_DATE_FORMATS = ['Auto', 'Day first (DD/MM/YYYY)', 'Month first (MM/DD/YYYY)']
DEFAULT_RF_PCT = 6.5
TARGET_RET_PCT = 15.0      # P(12M return > 15%) in the Performance table and factsheets
TARGET_EXCESS_PCT = 2.0    # P(excess over benchmark > 2%) and avg 12M return when excess > 2%   # default annual risk-free rate (%) — user can change it in the app

# Acquire a module-level logger; all records from this file will be
# tagged with the module name for easy filtering in log files.
log = get_logger(__name__)
log.info("app_final_updated.py loaded — Streamlit session starting")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)
log.debug("Streamlit page config applied")

# ─────────────────────────────────────────────
# THEME / CSS  (dark by default; "Light mode" switch in the header)
# ─────────────────────────────────────────────
if 'light_mode' not in st.session_state:                    # a shared link can open in light mode
    st.session_state['light_mode'] = st.query_params.get('theme') == 'light'
LIGHT = bool(st.session_state['light_mode'])

# Dark-theme colour → light-theme colour (by RGB, so hex and rgba() with any alpha both map)
_LIGHT_HEX = {
    # backgrounds
    '#04080F': '#F5F7FB', '#0A1220': '#FFFFFF', '#0D1626': '#FFFFFF', '#111E35': '#EAF1FA',
    '#0F1A2E': '#F1F5F9', '#12203A': '#EEF4FB', '#16233A': '#FFFFFF', '#1A2B45': '#E2E8F0',
    '#243855': '#CBD5E1', '#2C4468': '#94A3B8', '#3D5470': '#94A3B8', '#0F172A': '#F1F5F9',
    # text
    '#FFFFFF': '#0F172A', '#E8EFF8': '#0F172A', '#E2EAF4': '#1E293B', '#C8D8EA': '#334155',
    '#B8D8EA': '#075985', '#8BAAC8': '#475569', '#6B85A8': '#64748B', '#6B7F99': '#64748B',
    # accents and series colours (darker so they read on white)
    '#00CFFF': '#0284C7', '#A78BFA': '#7C3AED', '#FFB84D': '#C2410C', '#F472B6': '#DB2777',
    '#38BDF8': '#0E7490', '#E879F9': '#A21CAF', '#FACC15': '#A16207', '#60A5FA': '#2563EB',
    '#FB923C': '#EA580C', '#818CF8': '#4F46E5', '#FCD34D': '#B45309', '#67E8F9': '#0891B2',
    '#C084FC': '#9333EA', '#FCA5A5': '#B91C1C', '#93C5FD': '#1D4ED8', '#94A3B8': '#64748B',
    # good / bad
    '#FF4E6A': '#DC2626', '#FF8A9B': '#DC2626', '#00E5A0': '#059669', '#FFC2CC': '#991B1B',
    '#B8EAD8': '#065F46', '#FFD9A0': '#92400E',
}
_LIGHT_RGB = {tuple(int(k[i:i + 2], 16) for i in (1, 3, 5)): tuple(int(v[i:i + 2], 16) for i in (1, 3, 5))
              for k, v in _LIGHT_HEX.items()}
_LIGHT_RGB[(10, 18, 32)] = (255, 255, 255)
_LIGHT_RGB[(26, 43, 69)] = (148, 163, 184)
_LIGHT_RGB[(36, 56, 85)] = (148, 163, 184)
_LIGHT_RGB[(15, 26, 46)] = (241, 245, 249)
_LIGHT_RGB[(107, 133, 168)] = (100, 116, 139)
_LIGHT_RGB[(255, 255, 255)] = (15, 23, 42)          # white lines / overlays → dark, keeping their alpha
_COLOR_RE = re.compile(r'#([0-9A-Fa-f]{6})\b|rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(,\s*[\d.]+\s*)?\)')


def to_light(text: str) -> str:
    """Swap every dark-theme colour in a CSS / HTML / JSON string for its light-theme colour."""
    def _swap(m):
        if m.group(1):
            rgb = tuple(int(m.group(1)[i:i + 2], 16) for i in (0, 2, 4))
            new = _LIGHT_RGB.get(rgb)
            return '#%02X%02X%02X' % new if new else m.group(0)
        rgb = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
        new = _LIGHT_RGB.get(rgb)
        if not new:
            return m.group(0)
        a = m.group(5)
        return f"rgba({new[0]},{new[1]},{new[2]}{a.replace(' ', '')})" if a else f"rgb({new[0]},{new[1]},{new[2]})"
    return _COLOR_RE.sub(_swap, text)


def themed(text: str) -> str:
    """Return text as-is in dark mode, recoloured in light mode."""
    return to_light(text) if LIGHT else text


def md(body, *args, **kwargs):
    """st.markdown that recolours inline HTML colours in light mode."""
    return st.markdown(themed(body) if isinstance(body, str) else body, *args, **kwargs)


# Extra rules for Streamlit's own widgets, which take their colours from the dark theme file
LIGHT_EXTRA_CSS = """
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: #F5F7FB !important; }
[data-testid="stMarkdownContainer"] code { background: #EEF2F7 !important; color: #0F172A !important; }
/* inputs: number, date, text, multiselect, file drop zone */
[data-baseweb="input"], [data-baseweb="input"] > div, [data-baseweb="base-input"],
[data-baseweb="textarea"], div[data-baseweb="select"] > div,
[data-testid="stNumberInputContainer"], [data-testid="stFileUploaderDropzone"] {
    background-color: #FFFFFF !important; border-color: #CBD5E1 !important; }
[data-baseweb="input"] input, [data-baseweb="base-input"] input, textarea, [data-testid="stNumberInput"] input {
    background-color: #FFFFFF !important; color: #0F172A !important; -webkit-text-fill-color: #0F172A !important; }
[data-testid="stNumberInput"] button { background-color: #F1F5F9 !important; color: #0F172A !important; }
[data-testid="stNumberInput"] button svg { fill: #334155 !important; }
[data-baseweb="tag"] { background-color: #E0F2FE !important; }
[data-baseweb="tag"] span, [data-baseweb="tag"] svg { color: #075985 !important; fill: #075985 !important; }
/* buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stBaseButton-secondary"],
[data-testid="stFileUploaderDropzone"] button {
    background-color: #FFFFFF !important; color: #0F172A !important; border: 1px solid #CBD5E1 !important; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: #0284C7 !important; color: #0284C7 !important; }
.stButton > button p, .stDownloadButton > button p { color: inherit !important; }
[data-testid="stBaseButton-primary"] { background-color: #0284C7 !important; color: #FFFFFF !important; }
[data-testid="stBaseButton-primary"] p { color: #FFFFFF !important; }
/* radio / checkbox / toggle */
[data-baseweb="radio"] div:first-child, [data-baseweb="checkbox"] span { border-color: #94A3B8 !important; }
/* expanders, alerts, popovers, tooltips, calendar */
[data-testid="stExpander"] details { border-color: #CBD5E1 !important; background-color: #FFFFFF !important; }
[data-testid="stExpander"] summary:hover { background-color: #F1F5F9 !important; }
[data-testid="stExpander"] summary svg { fill: #334155 !important; color: #334155 !important; }
[data-testid="stAlertContentInfo"], [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) { background-color: #E0F2FE !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { background-color: #FEF3C7 !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) { background-color: #FEE2E2 !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { background-color: #DCFCE7 !important; }
[data-testid="stTooltipContent"], div[data-baseweb="tooltip"] > div { background-color: #FFFFFF !important; color: #0F172A !important; border: 1px solid #CBD5E1; }
div[data-baseweb="calendar"], div[data-baseweb="calendar"] * { background-color: #FFFFFF !important; color: #0F172A !important; }
div[data-baseweb="calendar"] [aria-selected="true"] { background-color: #0284C7 !important; color: #FFFFFF !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #475569 !important; }
[data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg { stroke: #64748B !important; color: #64748B !important; }
/* tables shown as HTML in light mode */
.lt-wrap { overflow: auto; border: 1px solid #E2E8F0; border-radius: 8px; margin-bottom: 8px; background: #FFFFFF; }
.lt-wrap table { width: 100%; border-collapse: collapse; font-size: 13px; }
.lt-wrap th, .lt-wrap td { padding: 6px 12px; border-bottom: 1px solid #E2E8F0; white-space: nowrap; color: #0F172A; }
.lt-wrap thead th { position: sticky; top: 0; background: #F1F5F9; color: #334155 !important; font-weight: 600;
                    text-align: right; z-index: 1; }
.lt-wrap tbody th { text-align: left; color: #334155 !important; font-weight: 500; background: #FFFFFF; }
.lt-wrap td { font-family: 'Space Mono', monospace; font-size: 12.5px; }
.lt-wrap tbody tr:hover td, .lt-wrap tbody tr:hover th { background-color: #F8FAFC; }
/* dashboard title: one solid navy blue (no fade) */
.dash-title { background: none !important; color: #1E3A5F !important; -webkit-text-fill-color: #1E3A5F !important; }
/* Streamlit 1.5x+ widgets (react-aria): select, multiselect, date, number, text */
[data-testid="stSelectbox"] [role="group"], [data-testid="stMultiSelect"] [role="group"],
[data-testid="stDateInputField"], [data-testid="stNumberInputContainer"], [data-testid="stTextInput"] [role="group"],
[data-testid="stFileChip"] {
    background-color: #FFFFFF !important; border-color: #CBD5E1 !important; }
[data-testid="stSelectbox"] [role="group"] *, [data-testid="stDateInputField"] *,
[data-testid="stNumberInputContainer"] input, [data-testid="stFileChip"] * {
    color: #0F172A !important; -webkit-text-fill-color: #0F172A !important; }
[data-testid="stSelectbox"] svg, [data-testid="stMultiSelect"] svg, [data-testid="stDateInputField"] svg { color: #475569 !important; }
[data-testid="stMultiSelect"] [data-tag] { background-color: #E0F2FE !important; border: 1px solid #BAE6FD !important; }
[data-testid="stMultiSelect"] [data-tag] * { color: #075985 !important; }
[data-testid="stMultiSelect"] input { color: #0F172A !important; }
/* radio circles and check boxes that are not selected */
[data-testid="stRadioOption"]:not([data-selected="true"]) > div > div:first-child,
[data-testid="stCheckbox"]:not([data-selected="true"]):has(input:not([role="switch"])) label > div:first-of-type {
    background-color: #FFFFFF !important; border: 1px solid #94A3B8 !important; }
/* dropdown lists, date picker and other pop-ups */
[role="listbox"], [role="dialog"], [data-placement] { background-color: #FFFFFF !important; color: #0F172A !important; }
[role="option"] { background-color: #FFFFFF !important; color: #0F172A !important; }
[role="option"] * { color: #0F172A !important; }
[role="option"]:hover, [role="option"][data-focused], [role="option"][data-hovered] { background-color: #F1F5F9 !important; }
[role="option"][aria-selected="true"], [role="option"][data-selected] { background-color: #E0F2FE !important; }
[role="dialog"] [role="grid"] *, [data-placement] [role="grid"] * { color: #0F172A !important; }
</style>
"""

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background: #04080F;
    color: #E8EFF8;
}

/* Force all text to be visible */
p, span, div, label, li, td, th {
    color: #E8EFF8;
}

/* Header */
.dash-header {
    background: linear-gradient(135deg, #0D1626 0%, #111E35 100%);
    border: 1px solid #243855;
    border-radius: 14px;
    padding: 24px 32px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 16px;
}
.dash-title {
    font-family: 'Syne', sans-serif;
    font-size: 26px;
    font-weight: 800;
    background: linear-gradient(90deg, #FFFFFF 0%, #00CFFF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.dash-sub {
    color: #8BAAC8;
    font-size: 13px;
    margin-top: 4px;
    font-family: 'Space Mono', monospace;
}

/* Streamlit native metric labels & values */
[data-testid="stMetricLabel"] {
    color: #8BAAC8 !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 28px !important;
    font-weight: 700 !important;
    font-family: 'Space Mono', monospace !important;
}

/* Section titles */
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 18px;
    font-weight: 700;
    color: #FFFFFF;
    margin-bottom: 4px;
}
.section-sub {
    color: #8BAAC8;
    font-size: 13px;
    margin-bottom: 16px;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    background: #0A1220;
    border-bottom: 1px solid #1A2B45;
    gap: 0;
}
.stTabs [data-baseweb="tab"] {
    color: #8BAAC8 !important;
    font-family: 'DM Sans', sans-serif;
    font-size: 14px;
    font-weight: 500;
    padding: 10px 20px;
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
}
.stTabs [aria-selected="true"] {
    color: #00CFFF !important;
    border-bottom: 2px solid #00CFFF !important;
    background: transparent !important;
}
.stTabs [data-baseweb="tab-panel"] {
    padding-top: 20px;
    background: transparent;
}

/* Slider labels */
[data-testid="stSlider"] label,
[data-testid="stSlider"] p {
    color: #C8D8EA !important;
    font-size: 14px !important;
    font-weight: 500 !important;
}
.stSlider [data-testid="stWidgetLabel"] p {
    color: #C8D8EA !important;
    font-size: 14px !important;
}

/* Date input labels */
[data-testid="stDateInput"] label,
[data-testid="stDateInput"] p {
    color: #C8D8EA !important;
    font-size: 14px !important;
    font-weight: 500 !important;
}

/* File uploader text */
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] p,
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stFileUploaderDropzone"] span {
    color: #C8D8EA !important;
    font-size: 14px !important;
}
/* Selectbox dropdown menu (options list) — BaseWeb renders this in a portal,
   so it needs its own explicit targeting separate from the closed widget */
[data-baseweb="popover"] [data-baseweb="menu"] {
    background-color: #0A1220 !important;
    border: 1px solid #243855 !important;
}
[data-baseweb="popover"] [data-baseweb="menu"] li {
    background-color: #0A1220 !important;
    color: #E8EFF8 !important;
}
[data-baseweb="popover"] [data-baseweb="menu"] li:hover {
    background-color: #1A2B45 !important;
    color: #FFFFFF !important;
}
/* Highlighted/selected option gets a subtle accent tint */
[data-baseweb="popover"] [data-baseweb="menu"] li[aria-selected="true"] {
    background-color: rgba(0,207,255,0.12) !important;
    color: #00CFFF !important;
}

/* Closed selectbox widget itself — ensure selected value text is visible too */
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background-color: #0F1A2E !important;
    color: #E8EFF8 !important;
    border-color: #243855 !important;
}
            /* Dropdown popover container */
div[data-baseweb="popover"] {
    background-color: #0A1220 !important;
}
div[data-baseweb="popover"] > div {
    background-color: #0A1220 !important;
}

/* The menu/listbox itself */
ul[role="listbox"],
div[data-baseweb="menu"] {
    background-color: #0A1220 !important;
    border: 1px solid #243855 !important;
}

/* Individual options */
li[role="option"],
ul[role="listbox"] li {
    background-color: #0A1220 !important;
    color: #E8EFF8 !important;
}
li[role="option"]:hover,
ul[role="listbox"] li:hover {
    background-color: #1A2B45 !important;
    color: #FFFFFF !important;
}
li[role="option"][aria-selected="true"] {
    background-color: rgba(0,207,255,0.12) !important;
    color: #00CFFF !important;
}

/* Text inside each option (BaseWeb sometimes wraps label text in an inner span/div) */
li[role="option"] * {
    color: inherit !important;
}
            
/* All widget labels globally */
[data-testid="stWidgetLabel"] p,
.stSelectbox label,
.stDateInput label,
.stNumberInput label,
.stTextInput label {
    color: #C8D8EA !important;
    font-size: 14px !important;
    font-weight: 500 !important;
}

/* Dataframe text */
.stDataFrame {
    background: #0A1220 !important;
}
.stDataFrame td, .stDataFrame th {
    color: #E8EFF8 !important;
}

/* Markdown text */
.stMarkdown p, .stMarkdown li, .stMarkdown span {
    color: #E8EFF8 !important;
    font-size: 14px;
}
.stMarkdown strong {
    color: #FFFFFF !important;
}

/* Divider */
hr {
    border-color: #243855;
    margin: 20px 0;
}

/* Info box */
.info-box {
    background: rgba(0,207,255,0.08);
    border: 1px solid rgba(0,207,255,0.25);
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 13px;
    color: #B8D8EA;
    margin-bottom: 16px;
    font-family: 'Space Mono', monospace;
}
.warning-box {
    background: rgba(255,184,77,0.08);
    border: 1px solid rgba(255,184,77,0.25);
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 13px;
    color: #FFB84D;
    margin-bottom: 16px;
}

/* Streamlit alert boxes (st.error / st.warning / st.info / st.success):
   the dark theme in .streamlit/config.toml gives each kind its own dark tint;
   keep the text light so it is always readable */
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlertContainer"] p {
    color: #E8EFF8 !important;
}
[data-testid="stExpander"] details,
[data-testid="stExpander"] summary {
    background-color: #0A1220 !important;
}

/* Closed selectbox: dark box + light text (covers newer Streamlit DOM) */
div[data-baseweb="select"] > div {
    background-color: #0F1A2E !important;
    border-color: #243855 !important;
}
div[data-baseweb="select"] * {
    color: #E8EFF8 !important;
}
div[data-baseweb="select"] svg {
    fill: #8BAAC8 !important;
}

/* Performance metrics table with hover tooltips */
.mt-wrap { overflow-x: auto; padding-bottom: 6px; }
.mtable { width: 100%; border-collapse: collapse; font-size: 13px; }
.mtable th, .mtable td { padding: 7px 12px; border-bottom: 1px solid #1A2B45; white-space: nowrap; }
.mtable thead th { background: #0A1220; color: #C8D8EA !important; font-weight: 600; text-align: right; }
.mtable thead th.mt-label { text-align: left; }
.mtable td { text-align: right; color: #E8EFF8 !important; font-family: 'Space Mono', monospace; font-size: 12.5px; }
.mtable td.mt-neg { color: #FF8A9B !important; }
.mtable th.mt-label { text-align: left; color: #C8D8EA !important; font-weight: 500; background: #0A1220;
                      position: sticky; left: 0; z-index: 2; }
.mtable tbody tr:hover td, .mtable tbody tr:hover th { background: #12203A; }
.mtable tr.mt-sep td, .mtable tr.mt-sep th { border-top: 2px solid #2C4468; }
.mt-tip { position: relative; cursor: help; border-bottom: 1px dotted #6B85A8; }
.mt-i { color: #6B85A8 !important; font-size: 11px; margin-left: 5px; }
.mt-tiptext { visibility: hidden; opacity: 0; position: absolute; left: calc(100% + 14px); top: -8px; z-index: 99;
              width: 340px; white-space: normal; background: #16233A; color: #E8EFF8 !important;
              border: 1px solid #2C4468; border-radius: 8px; padding: 10px 12px; font-size: 12px;
              font-weight: 400; line-height: 1.5; box-shadow: 0 8px 24px rgba(0,0,0,0.45);
              transition: opacity 0.12s; }
.mt-tip:hover .mt-tiptext { visibility: visible; opacity: 1; }
.mt-up .mt-tiptext { top: auto; bottom: -8px; }          /* lower rows open upwards */
.mtable th.mt-label:hover { z-index: 30; }               /* keep the open tooltip above other rows */

/* Data check rows */
.check-row {
    font-size: 13px;
    padding: 6px 10px;
    border-radius: 6px;
    margin-bottom: 4px;
}
.check-ok   { background: rgba(0,229,160,0.06);  color: #B8EAD8 !important; }
.check-warn { background: rgba(255,184,77,0.08); color: #FFD9A0 !important; }
.check-err  { background: rgba(255,78,106,0.10); color: #FFC2CC !important; }

/* Bordered filter container */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #243855 !important;
    background: rgba(15,26,46,0.45);
}

/* Hide streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
.block-container {
    padding-top: 20px;
    padding-bottom: 40px;
    max-width: 1400px;
}
</style>
"""
st.markdown(to_light(_CSS) + LIGHT_EXTRA_CSS if LIGHT else _CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PALETTE (no red/green for portfolios)
# ─────────────────────────────────────────────
PALETTE = [
    '#00CFFF', '#A78BFA', '#FFB84D', '#F472B6', '#38BDF8',
    '#E879F9', '#FACC15', '#60A5FA', '#FB923C', '#818CF8',
    '#FCD34D', '#67E8F9', '#C084FC', '#FCA5A5', '#93C5FD',
]
if LIGHT:
    PALETTE = [_LIGHT_HEX.get(c, c) for c in PALETTE]

PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(10,18,32,0.6)',
    font=dict(family='DM Sans', color='#C8D8EA', size=12),
    xaxis=dict(
        gridcolor='rgba(26,43,69,0.5)',
        linecolor='rgba(36,56,85,0.8)',
        tickcolor='rgba(26,43,69,0)',
        tickfont=dict(family='Space Mono', size=11, color='#C8D8EA'),
        title_font=dict(family='DM Sans', size=13, color='#E8EFF8'),
        showgrid=True,
    ),
    yaxis=dict(
        gridcolor='rgba(26,43,69,0.5)',
        linecolor='rgba(36,56,85,0.8)',
        tickcolor='rgba(26,43,69,0)',
        tickfont=dict(family='Space Mono', size=11, color='#C8D8EA'),
        title_font=dict(family='DM Sans', size=13, color='#E8EFF8'),
        showgrid=True,
    ),
    legend=dict(
        bgcolor='rgba(10,18,32,0.8)',
        bordercolor='#243855',
        borderwidth=1,
        font=dict(family='DM Sans', size=12, color='#E8EFF8'),
    ),
    margin=dict(l=60, r=30, t=40, b=60),
    hovermode='x unified',
)

# ─────────────────────────────────────────────
# CHART HELPERS
# ─────────────────────────────────────────────

def apply_layout(fig, title='', yaxis_title='', xaxis_title=''):
    """
    Apply the shared dark-theme Plotly layout to a figure.
    Logs the chart title for breadcrumb tracing in the log file.
    """
    fig.update_layout(**PLOTLY_LAYOUT)
    if title:
        fig.update_layout(
            title=dict(text=title, font=dict(family='Syne', size=15, color='#FFFFFF'), x=0)
        )
    if yaxis_title:
        fig.update_yaxes(
            title_text=yaxis_title,
            title_font=dict(size=13, color='#E8EFF8', family='DM Sans'),
            tickfont=dict(size=11, color='#C8D8EA', family='Space Mono'),
        )
    if xaxis_title:
        fig.update_xaxes(
            title_text=xaxis_title,
            title_font=dict(size=13, color='#E8EFF8', family='DM Sans'),
            tickfont=dict(size=11, color='#C8D8EA', family='Space Mono'),
        )
    # Ensure axis tick fonts are always visible even without explicit axis titles
    fig.update_xaxes(tickfont=dict(size=11, color='#C8D8EA', family='Space Mono'))
    fig.update_yaxes(tickfont=dict(size=11, color='#C8D8EA', family='Space Mono'), tickformat='.2f')
    log.debug("apply_layout: chart='%s' styled", title or '(untitled)')
    return fig


def fmt_pct(v):
    """Format a decimal fraction as a signed percentage string (e.g. +12.34 %)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '—'
    return f"{v*100:+.2f}%"


def text_table(num_df: pd.DataFrame, fmt, style_fn=None, axis=0):
    """
    Show a numeric table as finished text ('—' for missing), keeping colours
    worked out from the real numbers. Streamlit prints 'None' for missing
    values in styled tables, so the text is prepared here instead.
    """
    num_df = num_df.astype(float)
    text = num_df.map(lambda x: fmt(x) if pd.notna(x) else '—')
    sty = text.style.set_properties(**{'text-align': 'right'})
    if style_fn is not None:
        if axis == 1:
            css = pd.DataFrame([style_fn(r) for _, r in num_df.iterrows()],
                               index=num_df.index, columns=num_df.columns)
        else:
            css = pd.DataFrame({c: style_fn(num_df[c]) for c in num_df.columns}, index=num_df.index)
        sty = sty.apply(lambda _: css, axis=None)
    return sty


def show_chart(fig, **kwargs):
    """st.plotly_chart, recoloured for light mode."""
    if LIGHT:
        fig = go.Figure(json.loads(to_light(fig.to_json())))
        fig.update_layout(modebar=dict(bgcolor='rgba(0,0,0,0)', color='#64748B', activecolor='#0284C7'))
        for tr in fig.data:                      # text drawn inside coloured bars stays white
            if getattr(tr, 'textposition', None) == 'inside':
                tr.update(textfont_color='#FFFFFF', insidetextfont_color='#FFFFFF')
    return st.plotly_chart(fig, **kwargs)


def show_table(data, height=None, hide_index=False, **kwargs):
    """
    st.dataframe in dark mode. In light mode Streamlit's table grid would stay dark (it is drawn on a
    canvas the page styles cannot reach), so the table is shown as a styled HTML table instead,
    keeping the same cell colours (recoloured for light mode).
    """
    if not LIGHT:
        if height is not None:
            kwargs['height'] = height
        return st.dataframe(data, hide_index=hide_index, **kwargs)
    sty = data if hasattr(data, 'to_html') and not isinstance(data, pd.DataFrame) else None
    if sty is None:
        frame = data.copy()
        num = frame.select_dtypes('number').columns
        sty = frame.style.format({c: '{:.2f}' for c in num}, na_rep='—')
    if hide_index:
        sty = sty.hide(axis='index')
    elif any(n is not None for n in sty.data.index.names):
        sty = sty.hide(axis='index', names=True)     # no extra header row just for the index name
    html = to_light(sty.to_html())
    max_h = f"max-height:{height}px;" if height else "max-height:520px;"
    md(f'<div class="lt-wrap" style="{max_h}">{html}</div>', unsafe_allow_html=True)


def fmt_val(v, decimals=2):
    """Format a numeric value to a fixed number of decimal places."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '—'
    return f"{v:.{decimals}f}"


METRIC_GLOSSARY = """
| Metric | What it tells you | How it is worked out |
|---|---|---|
| **CAGR** | Average yearly growth | (End NAV ÷ Start NAV) ^ (365 ÷ days) − 1, from every NAV |
| **CAGR since inception** | Growth from the first NAV in the file to the end date | Same formula, from the portfolio's first NAV |
| **Annual Std Dev** | How much returns swing (risk) | STDEV of month-end returns × √12 |
| **Coefficient of Variation** | Risk per unit of return | Annual Std Dev ÷ \\|CAGR\\| (lower is better) |
| **Sharpe Ratio** | Return above risk-free per unit of risk | ((1 + average monthly excess return) ^ 12 − 1) ÷ (STDEV of monthly excess returns × √12). Excess = return − that month's risk-free rate |
| **Sortino Ratio** | Like Sharpe, but only counts bad swings | Same top part as Sharpe ÷ downside deviation: √(sum of squared negative monthly excess returns ÷ number of all months) × √12 |
| **Max Drawdown** | Worst fall from a peak | Lowest value of (NAV ÷ running peak − 1) |
| **Calmar Ratio** | Return per unit of worst fall | CAGR ÷ \\|Max Drawdown\\| |
| **VaR (historical)** | A loss level passed only in the worst 5% (or 1%) of periods | 5th (or 1st) percentile of actual returns, linear interpolation (like Excel PERCENTILE.INC). 1 month uses separate calendar months; 3–12 months use overlapping windows starting on every date. Shown as a negative return |
| **VaR (Monte Carlo)** | Same question, using 10,000 simulated paths | Stationary block bootstrap of real monthly returns: blocks of consecutive months (average length picked by the Politis–White method, or set by hand) are chained into 12-month paths; each holding period uses the first 1/3/6/9/12 months of every path |
| **CVaR (Expected Shortfall)** | The average loss in those worst periods | Average of all returns at or below the VaR. Always equal to or worse than VaR |
| **Beta** | How strongly the portfolio moves with the benchmark | SLOPE of monthly portfolio returns on monthly benchmark returns |
| **Tracking Error** | How differently it moves from the benchmark | STDEV of monthly (portfolio − benchmark) returns × √12 |
| **Information Ratio** | Extra return over the benchmark per unit of tracking error | ((1 + average monthly (portfolio − benchmark)) ^ 12 − 1) ÷ Tracking Error |
| **Treynor Ratio** *(Risk return profile)* | Return above risk-free per unit of market risk | Same top part as Sharpe ÷ Beta |
| **Jensen's Alpha** *(Risk return profile)* | Return not explained by the market | Regression of monthly portfolio excess returns on benchmark excess returns, each month's risk-free rate; the intercept is annualised: (1 + alpha) ^ 12 − 1 |
| **Skewness / Kurtosis** | Shape of the return distribution | SKEW of monthly returns ÷ √12; excess KURT of monthly returns ÷ 12 (scaled to a year) |
| **Capture Ratio** | Gains caught in up markets vs losses taken in down markets | Up capture ÷ Down capture. Each capture uses **monthly** returns (Morningstar method): annualised portfolio return ÷ annualised benchmark return in the benchmark's up (or down) months. Above 1 is better |

*Method*: same as the team's "Statistical Ratios" template. Daily and weekly NAVs are first turned into **month-end** NAVs; all ratios use those monthly returns (quarterly data uses quarterly returns, with 4 instead of 12). The **risk-free rate for a month = annual rate ÷ 12** (the uploaded history, or a rate entered manually). CAGR and Max Drawdown use every NAV.
"""


# ─────────────────────────────────────────────
# METRIC TOOLTIPS (shown on hover in the Performance table)
# ─────────────────────────────────────────────
METRIC_TIPS = {
    'Period': "The dates used for this column: from the first to the last NAV inside the dates set in Filters.",
    'CAGR (selected period)': "Average yearly growth over the dates in Filters. "
                              "Formula: (End NAV ÷ Start NAV) ^ (365 ÷ days) − 1. Higher is better.",
    'CAGR since inception': "Average yearly growth from the first NAV in the file to the end date in Filters, "
                            "even if the Start date in Filters is later.",
    'Annual Std Dev': "How much returns swing up and down in a year — a measure of risk. "
                      "STDEV of month-end returns × √12. Lower means steadier.",
    'Coefficient of Variation': "Risk per unit of return: Annual Std Dev ÷ |CAGR|. "
                                "Lower is better — less swing for each 1% of return.",
    'Sharpe Ratio': "Return earned above the risk-free rate for each unit of risk. From monthly returns: "
                    "((1 + average monthly excess return) ^ 12 − 1) ÷ (STDEV of monthly excess returns × √12), "
                    "where excess = return − that month's risk-free rate (annual ÷ 12). Higher is better; "
                    "below 0 means it earned less than the risk-free rate.",
    'Sortino Ratio': "Like Sharpe, but only counts the harmful swings: same top part ÷ downside deviation "
                     "(√(sum of squared negative monthly excess returns ÷ all months) × √12). Higher is better.",
    'Max Drawdown': "The worst fall from a previous peak to a later low within the dates in Filters. "
                    "Closer to 0% is better.",
    'Calmar Ratio': "Return for each unit of worst fall: CAGR ÷ |Max Drawdown|. Higher is better.",
    'VaR (12M, Monte Carlo)': "Value at Risk over a 12-month holding period: in 95% (or 99%) of 10,000 simulated "
                              "12-month periods the portfolio lost less than this (or gained). Paths are built "
                              "from blocks of real consecutive months; block length is picked automatically for "
                              "each portfolio. Closer to 0 (or positive) is better. Confidence is set in the "
                              "VaR & CVaR tab.",
    'CVaR (12M, Monte Carlo)': "Conditional VaR: the AVERAGE 12-month return in the worst 5% (or 1%) of the 10,000 "
                               "simulated periods — how bad a bad year really is. Always equal to or worse than VaR. "
                               "Closer to 0 is better.",
    'Benchmark CAGR (same dates)': "The benchmark's average yearly growth over exactly the dates where this "
                                   "portfolio also has NAVs — so the two can be compared fairly.",
    'Beta': "How much the portfolio tends to move when the benchmark moves 1% "
            "(slope of monthly portfolio returns on monthly benchmark returns). "
            "Below 1 = moves less than the market (more defensive); above 1 = moves more.",
    'Tracking Error': "How differently the portfolio moves from the benchmark, per year: "
                      "STDEV of monthly (portfolio − benchmark) returns × √12. "
                      "Higher = more different from the index.",
    'Information Ratio': "Extra return over the benchmark for each unit of tracking error: "
                         "((1 + average monthly (portfolio − benchmark)) ^ 12 − 1) ÷ Tracking Error. Higher is better; "
                         "above 0.50 is generally good.",
    'Capture Ratio': "Up capture ÷ Down capture, using monthly returns. Up capture = how much of the "
                     "benchmark's gains the portfolio caught in its up months; Down capture = how much of its "
                     "losses it took in its down months. Above 1 is better, e.g. 90% up ÷ 60% down = 1.50.",
}


TARGET_TIPS = {
    'p_ret_hist': "Share of past rolling 12-month periods (one starting on every date) in which the return was "
                  "above {t:g}%. Uses only what actually happened.",
    'p_ret_mc': "Share of 10,000 simulated 12-month periods with a return above {t:g}%. Paths are built from "
                "blocks of real consecutive months, so they include combinations that did not happen in order.",
    'p_ex_hist': "Share of past rolling 12-month periods in which the portfolio beat the benchmark by more than "
                 "{t:g} percentage points (portfolio 12M return − benchmark 12M return, same dates).",
    'p_ex_mc': "Share of 10,000 simulated 12-month periods in which the portfolio beat the benchmark by more than "
               "{t:g} points. Each simulated month uses the portfolio and benchmark return from the same real month.",
    'avg_hist': "Average portfolio 12-month return, counting only the past periods where it beat the benchmark "
                "by more than {t:g} points. Shows how much it typically earned when it outperformed.",
    'avg_mc': "Average portfolio 12-month return across the simulated periods where it beat the benchmark by more "
              "than {t:g} points.",
}


@st.cache_data(show_spinner=False)
def target_12m(nav: pd.Series, bench_s, af: int) -> dict:
    """Rolling 12-month outcomes (historical + Monte Carlo), cached per series."""
    return A.target_outcomes(nav, bench_s, af, months=12)


def metrics_html_table(rows, columns, col_colors, section_break_before=None) -> str:
    """
    Metrics table as HTML so each metric name can show a hover tooltip.
    rows = [(label, tooltip, [cell per column]), …]
    """
    import html as _html
    head = ''.join(
        f'<th style="border-top:3px solid {c}">{_html.escape(col)}</th>' for col, c in zip(columns, col_colors)
    )
    body = []
    for i, (label, tip, cells) in enumerate(rows):
        breaks = section_break_before if isinstance(section_break_before, (set, list, tuple)) else {section_break_before}
        classes = (['mt-sep'] if label in breaks else []) + (['mt-up'] if i >= len(rows) / 2 else [])
        sep = f' class="{" ".join(classes)}"' if classes else ''
        tds = ''.join(
            f'<td class="{"mt-neg" if str(v).startswith("-") else ""}">{_html.escape(str(v))}</td>' for v in cells
        )
        body.append(
            f'<tr{sep}><th class="mt-label"><span class="mt-tip">'
            f'{_html.escape(label)}<span class="mt-i">ⓘ</span>'
            f'<span class="mt-tiptext">{_html.escape(tip)}</span></span></th>{tds}</tr>'
        )
    return (f'<div class="mt-wrap"><table class="mtable"><thead><tr><th class="mt-label">Metric</th>{head}</tr>'
            f'</thead><tbody>{"".join(body)}</tbody></table></div>')


# ─────────────────────────────────────────────
# "HOW TO READ THIS" HELP — one short guide per tab
# ─────────────────────────────────────────────
HOW_TO = {
    'summary': """
- **Cards** show each portfolio's first and last NAV in the dates chosen in Filters, the total return over that time, and how many NAV values it has.
- **Trailing Returns** are point-to-point returns ending on the *End date* in Filters. Periods longer than 1 year (3Y, 5Y, Since Inception) are **annualised**, so they are yearly averages, not totals.
- **Since Inception** always starts at the portfolio's **first NAV in the file**, even if your Start date is later.
- A **—** means there isn't enough history for that period (e.g. a 3-year-old fund has no 5Y return).
""",
    'performance': """
- Each **column** is a portfolio (the benchmark is the last, grey column); each **row** is a metric, calculated only over the dates in Filters.
- **Hover over any metric name** (the ⓘ) to see what it means and how it is worked out.
- **Higher is better** for CAGR, Sharpe, Sortino, Calmar, Information Ratio and Capture Ratio. **Lower is better** for Std Dev and Coefficient of Variation. Max Drawdown closer to 0 is better.
- **Sharpe / Sortino** subtract the risk-free rate set in Filters (annual ÷ 12 for each month), so a value below 0 means the portfolio earned less than the risk-free rate.
- Std Dev, Sharpe, Sortino, Beta, Tracking Error and Information Ratio use **month-end returns** (the team's Statistical Ratios template method), even for daily data. CAGR and Max Drawdown use every NAV.
- **Beta** below 1 means the portfolio moves less than the benchmark (more defensive).
- **Capture Ratio 1.50** means the portfolio's share of the benchmark's gains (in up months) is 1.50× its share of the benchmark's losses (in down months) — above 1 is what you want.
- If portfolios start on different dates, their numbers cover different periods. Tick **Common period only** in Filters for a fair comparison.
- **VaR / CVaR**: worked out for a **12-month** holding period with the **Monte Carlo** method — how much could be lost in a bad 12-month period (VaR = the 1-in-20 loss, CVaR = the average of those worst cases). Other holding periods and charts are in the **VaR & CVaR** tab.
""",
    'nav': """
- Each line shows how the portfolio's NAV moved over the dates in Filters. The **grey dashed line** is the benchmark.
- Tick **Rebase to 100** to start every line at 100. Then the value on any date shows how ₹100 invested at the start would have grown, so lines can be compared directly.
- A **steeper** line means faster growth; a **smoother** line means less risk.
""",
    'drawdown': """
- A **drawdown** is how far the NAV is below its highest point so far. 0% means the portfolio is at a new high; −20% means it is 20% below its peak.
- The **✱ marker** shows each portfolio's worst point (Max Drawdown). **Days to Recover** = calendar days from that low until the NAV got back to its old peak.
- **How the schemes did in the benchmark's 5 worst falls** takes the benchmark's 5 deepest falls (peak → lowest point) and shows, for each scheme, its return over **exactly the same dates** and how many days it took to get back.
  - **Green** cell = the scheme fell less than the benchmark (it protected capital); **red** = it fell more.
  - A **positive** number means the scheme actually gained while the benchmark fell.
  - **Fewer days to recover** than the benchmark = the scheme bounced back faster.
- This shows how a scheme behaves in **the market's worst periods**, which matters more to investors than each scheme's own worst fall at a different time.
""",
    'yearly': """
- Each bar is the return in one **calendar year** (Jan–Dec).
- The **first and last years may be partial** — they start or end at the dates in Filters, so they are not full-year returns.
- In the table, each row is coloured from the **worst (light)** to the **best (darker green)** portfolio in that year.
- Look for **consistency**: a portfolio that beats the benchmark in most years is more reliable than one that wins big in a single year.
""",
    'rstd': """
- Each point is the **annualised volatility** (risk) over the window ending on that date, e.g. the last 39 months: STDEV of the monthly returns in the window × √12.
- **Higher** means returns swung more in that period. Spikes usually line up with market stress (e.g. 2020).
- Lines start later than the data because the first full window must pass before the first point.
- Daily and weekly data are converted to month-end values first, so the window is always in months.
""",
    'rsharpe': """
- Each point is the **Sharpe ratio** over the window ending on that date, same formula as the Performance tab: ((1 + average monthly excess return) ^ 12 − 1) ÷ (STDEV of monthly excess returns × √12).
- **Above 0** = the portfolio beat the risk-free rate in that window; **above 1** is generally considered good.
- A line that stays **steady and above the benchmark** shows the portfolio's risk-adjusted return is consistent, not just lucky in one period.
""",
    'rcagr': """
- Each point is the **annualised return (CAGR)** over the window ending on that date — what an investor who held for exactly that window would have earned per year.
- The lowest points show the **worst holding-period experience**; below 0 means an investor lost money over that window.
- The **heatmap table** shows the median rolling CAGR for every window from 12 to 60 months. Darker green = higher return within that column.
- The default window is the one that *happened* to give the highest median CAGR in this data — it is not a recommended holding period.
""",
    'robust': """
**What this analysis asks:** *"How would the portfolio do if the future had more (or fewer) bad years than the past?"*

**How it works**
- A **12-month holding period** starts at every month-end, giving one 12-month return (= 1-year CAGR) per window for the portfolio and the benchmark.
- A window is a **win** if the benchmark's 12-month return is **above 0**, otherwise a **loss**.
- **Win probability** = share of win windows. 0.00 = every year is a losing year for the market; 1.00 = every year is a winning year. Your actual history is marked on the line chart.
- For each win probability, 1,000 imaginary histories are built by drawing real past windows (with replacement) in that mix. The portfolio and benchmark returns from the same window are always drawn together.

**How to read the line chart**
- Each point is the **average 12-month return** in that scenario.
- **Gap between the lines** = how much the portfolio beats (or trails) the benchmark in that kind of market.
- **Left side (low win probability = mostly bad years):** a portfolio line well above the benchmark means it **protects capital** in weak markets.
- **Right side (high win probability = mostly good years):** shows whether it **keeps up** in strong markets.
- **Slope:** a flatter portfolio line than the benchmark's means returns depend less on the market's direction — a sign of a more robust strategy.
- If the portfolio line is above the benchmark **across the whole range**, it has beaten the index in both bad and good market mixes.

**How to read the box plot**
- Each box shows the spread of simulated 12-month returns at that win probability (box = middle 50%, line = median, dashed line = mean, whiskers = typical range, circles = outliers).
- Compare the **portfolio box (colour)** with the **benchmark box (grey)** at the same win probability:
  - Box **higher** → better returns in that market mix.
  - Box **shorter** → steadier, more predictable returns.
  - **Lower whisker higher** → smaller losses in the worst cases.
- Look at the **left-hand boxes** most closely: they show how bad things can get when the market has many losing years.

**What it can and cannot tell you**
- ✅ Shows how the portfolio's past results hold up when the mix of good and bad market years changes.
- ⚠️ It only **reuses past windows**, so it can't show truly new kinds of markets.
- ⚠️ 12-month windows starting one month apart **share 11 of their 12 months**, and there are usually few loss windows. Low win-probability scenarios therefore repeat the same few bad periods many times, so the boxes look more certain than they really are.
- ⚠️ A win/loss split only looks at the market's **direction**, not how deep the fall was or which style (e.g. value, quality) was out of favour.
""",
    'risk': """
**What VaR and CVaR tell you**
- **VaR 95% = −8% (12 months)**: in 95% of simulated 12-month periods the portfolio lost **less than 8%** (or gained). Only the worst **1 in 20** were worse.
- **CVaR 95%**: the **average** result in those worst 1-in-20 periods — how bad "bad" really is. Always equal to or worse than VaR.
- **99%** looks at the worst 1 in 100 instead.
- Pick the **holding period** at the top (1 to 12 months). For long-only investors, 12 months is usually the most useful.

**How to read this tab**
- **"How bad can a bad period get?"** — one row per portfolio, safest at the top. Solid bar = VaR, faded bar = CVaR. Compare each scheme with the grey benchmark bar.
- **"What it means in rupees"** — the same numbers for an amount you type in: the chance of any loss, the 1-in-20 loss, the average loss in those bad cases, and the typical (median) result.
- **"All 10,000 simulated outcomes"** — the full spread of possible results for one portfolio. Red bars are the worst 1-in-20 outcomes; the lines mark VaR, CVaR and the median.
- **"Every holding period at a glance"** — VaR and CVaR for 1 to 12 months in one table; deeper red = bigger loss.

---

**How the numbers are worked out (Monte Carlo)**
1. Take the portfolio's **real monthly returns** (month-end to month-end) over the dates in Filters.
2. **Build one imaginary 12-month path** from those real months:
   - Pick a random month to start, e.g. Oct 2008, and copy it.
   - For each next month, either **continue with the next real month** (Nov 2008, Dec 2008, …) or **jump to a new random month** and start a new run.
   - Runs last, on average, the **block length** (see below). At the end of the history it wraps around to the start.
3. Compound the path: (1 + r₁) × (1 + r₂) × … − 1.
4. Repeat to build **10,000 paths**. The 1 / 3 / 6 / 9 / 12-month results use the first 1 / 3 / 6 / 9 / 12 months of every path.
5. **VaR** = the 5th percentile of the 10,000 results; **CVaR** = the average of the worst 5% (about 500 paths).
6. A fixed random seed keeps the numbers the same each time the page reloads.

**What "block length" means**
- A **block** is a **run of consecutive real months** copied together into a path, e.g. Oct–Nov–Dec 2008.
- **Block length** = the **average** number of months in each run.
- **Why it matters:** bad months often come in groups (2008, 2020). Copying whole runs keeps them together. **Block length 1** breaks them up and usually **understates** risk; **longer blocks** keep crashes together but give fewer new combinations.
- **Auto (per portfolio)** picks the length from each portfolio's **own returns** (Politis–White method, as in the Python *arch* library), between 1 and 12 months — so it can differ between portfolios and change with the dates in Filters.
- Open **"Does the block length change the answer?"** to see whether the choice matters for a portfolio.

**Limits**
- The simulation only **reuses past months**. If the history has no crash, it will not invent one.
- Results depend on the **dates in Filters**: a period without a major fall gives smaller VaR.
- Each portfolio needs at least **24 monthly returns**.
""",
    'dist': """
- The curve shows how often each size of monthly return happened (a smoothed histogram). The **dashed grey curve** is a normal (bell) curve with the same mean and spread, for comparison.
- **Mean** = average monthly return; **Std** = typical size of swings.
- **Skew** below 0 = big losses are more common than big gains (a longer left tail); above 0 = the opposite.
- **Kurt** (excess kurtosis) above 0 = extreme months happen more often than a normal curve suggests ("fat tails").
- Skew and Kurt are **scaled to a year** as in the Risk Return Profile: monthly skew ÷ √12 and monthly kurtosis ÷ 12. The monthly values are shown in brackets.
- **Hit** = share of months with a positive return.
- The **red shaded area** is the part of the curve below 0% (losing months).
- The **orange dotted line** is the historical **VaR** and the **red dash-dot line** the **CVaR**, at the confidence chosen in the VaR & CVaR tab.
""",
}


def how_to(key: str):
    """Collapsible 'How to read this' guide at the top of a tab."""
    with st.expander("ℹ️ How to read this"):
        md(HOW_TO[key])


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
log.debug("Rendering dashboard header")
_hdr_l, _hdr_r = st.columns([6, 1], vertical_alignment='center')
with _hdr_r:
    st.toggle("☀️ Light mode", key='light_mode', help="Switch between the dark and light look. "
              "Numbers and charts stay the same.")
_hdr_l.markdown(themed("""
<div class="dash-header">
  <div style="width:40px;height:40px;background:linear-gradient(135deg,#00CFFF,#A78BFA);border-radius:10px;
              display:flex;align-items:center;justify-content:center;font-family:'Space Mono';font-weight:700;
              font-size:16px;color:#000;flex-shrink:0">P∑</div>
  <div>
    <div class="dash-title">Portfolio Analytics Dashboard</div>
    <div class="dash-sub">Upload NAV data · Pick portfolios, benchmark &amp; dates · Explore performance</div>
  </div>
</div>
"""), unsafe_allow_html=True)


# ─────────────────────────────────────────────
# FILE UPLOAD
# ─────────────────────────────────────────────
log.debug("Rendering file uploader widget")
upload_col, info_col = st.columns([2, 1])

with upload_col:
    uploaded = st.file_uploader(
        "Upload Excel / CSV file",
        type=['xlsx', 'xls', 'csv'],
        help="First column = Date | Remaining columns = Portfolio NAV series",
        label_visibility='collapsed',
    )

with info_col:
    # Shown until a file loads without errors, then cleared (see "Data check" below)
    help_slot = st.empty()

with help_slot.container():
    md("""
    <div class="info-box">
    📋 <b>Format:</b> First column = Date<br>
    &nbsp;&nbsp;&nbsp;&nbsp;Other columns = Portfolio NAV / index level<br>
    📅 Daily, weekly, monthly or quarterly data<br>
    🎯 Benchmark &amp; risk-free rate are set in <b>Filters</b>
    </div>
    """, unsafe_allow_html=True)
    st.download_button(
        "⬇️ Download sample template (Excel)",
        data=A.sample_nav_workbook(),
        file_name="portfolio_dashboard_template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        help="An example file with the right layout: NAV sheet, optional risk-free sheet and a ReadMe.",
        width='stretch',
    )
    st.caption("📄 After uploading, open **Download factsheets** (PDF) just below the Filters.")


# ─────────────────────────────────────────────
# LOAD & PROCESS DATA
# ─────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_raw(file_bytes: bytes, filename: str, sheet_name=0) -> pd.DataFrame:
    """Read the file as-is (no date parsing). Cached per file + sheet."""
    log.info("load_raw: reading file='%s' sheet='%s'", filename, sheet_name)
    return A.read_table(file_bytes, filename, sheet_name)


@st.cache_data(show_spinner=False)
def load_clean(file_bytes: bytes, filename: str, sheet_name, date_format: str):
    """Parse dates, clean numbers and run the data checks. Cached."""
    raw = load_raw(file_bytes, filename, sheet_name)
    df_c, rep = A.prepare_data(raw, date_format)
    log.info("load_clean: shape=%s warnings=%d errors=%d", df_c.shape, len(rep.warnings), len(rep.errors))
    return df_c, rep


def _looks_like_nav(file_bytes: bytes, name) -> bool:
    """Quick check: first column mostly dates + at least one numeric column."""
    try:
        head = pd.read_excel(io.BytesIO(file_bytes), sheet_name=name, nrows=30)
        if head.shape[1] < 2 or head.empty:
            return False
        first = head.iloc[:, 0].dropna()
        if first.empty:
            return False
        if pd.api.types.is_datetime64_any_dtype(first):
            dates_ok = True
        else:
            dates_ok = pd.to_datetime(first.astype(str), errors='coerce', dayfirst=True,
                                      format='mixed').notna().mean() >= 0.8
        nums_ok = head.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').notna().any().any()
        return bool(dates_ok and nums_ok)
    except Exception:
        return False


def show_expected_layout():
    """On-screen example of a correct file, shown together with any error that stops the file loading."""
    with st.container(border=True):
        md('<div class="section-title" style="font-size:15px;margin-top:0">📋 How your file should look</div>',
                    unsafe_allow_html=True)
        ex_c1, ex_c2 = st.columns([3, 2])
        with ex_c1:
            show_table(A.sample_nav_frame().head(6), hide_index=True, width='stretch')
            st.caption("… one row per date — daily, weekly, monthly or quarterly. Row 1 holds the column names.")
        with ex_c2:
            md(
                "- **First column = Date** (DD/MM/YYYY, YYYY-MM-DD or real Excel dates)\n"
                "- **Every other column = one portfolio's NAV** (or an index level), with its name in row 1\n"
                "- **Only numbers** in the NAV columns — blank cells are fine\n"
                "- A **benchmark** (e.g. Nifty 50) can be a column here, or uploaded separately in Filters\n"
                "- **Common problems:** title or note rows above the column names, text in the Date column, "
                "merged cells, or text / % signs inside NAV cells"
            )
            st.download_button(
                "⬇️ Download this example (Excel)", data=A.sample_nav_workbook(),
                file_name="portfolio_dashboard_template.xlsx", key='tmpl_on_error',
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )


def pick_sheet(file_bytes: bytes, filename: str, label: str, key: str):
    """Sheet picker for Excel files. Returns the sheet name (or 0 for CSV)."""
    if not filename.lower().endswith(('.xlsx', '.xls')):
        return 0
    try:
        sheet_names = pd.ExcelFile(io.BytesIO(file_bytes)).sheet_names
    except Exception as e:
        log.error("Failed to read sheet names for '%s': %s", filename, e, exc_info=True)
        st.error(f"Could not open '{filename}' as an Excel file. Please check the file.")
        with st.expander("Show technical details"):
            st.code(str(e))
        show_expected_layout()
        st.stop()
    if len(sheet_names) == 1:
        return sheet_names[0]
    nav_ok = {nm: _looks_like_nav(file_bytes, nm) for nm in sheet_names}
    log.info("Sheet NAV check (%s): %s", filename, nav_ok)
    default_idx = next((i for i, nm in enumerate(sheet_names) if nav_ok[nm]), 0)
    chosen = st.selectbox(
        label, options=sheet_names, index=default_idx, key=key,
        format_func=lambda nm: f"{nm}  ✓ NAV data" if nav_ok[nm] else f"{nm}  (not NAV data)",
        help="First column = Date | Remaining columns = NAV / index values",
    )
    if not any(nav_ok.values()):
        st.warning("No sheet in this file looks like NAV data. The first column should hold dates "
                   "and the other columns NAV values.")
    return chosen


# ── Guard: nothing to show without a file ────────────────────────────
if uploaded is None:
    log.info("No file uploaded yet — showing placeholder screen")
    md("""
    <div style="text-align:center;padding:60px 40px;color:#3D5470;">
        <div style="font-size:48px;margin-bottom:16px;opacity:0.4">📊</div>
        <div style="font-family:'Syne',sans-serif;font-size:18px;color:#6B85A8;">Upload a file above to begin</div>
        <div style="font-size:13px;color:#6B85A8;margin-top:8px">Not sure about the format? Download the sample template on the right.</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

file_bytes = uploaded.getvalue()
log.info("File received: name='%s' size=%d bytes", uploaded.name, len(file_bytes))

sheet_name = pick_sheet(file_bytes, uploaded.name, "Sheet containing NAV data", 'sheet_select')

# ── Reset filters when a new file / sheet is loaded ──────────────────
FILTER_KEYS = ['date_format', 'freq_choice', 'f_bench', 'f_portfolios', 'f_all', 'f_start', 'f_end',
               'f_common', 'rf_mode', 'rf_rate', '_rf_rate_saved', 'nav_rebase']
# file_id changes on every upload, so uploading the SAME file again also starts fresh
file_sig = (hashlib.md5(file_bytes).hexdigest()[:12] + '|' + str(getattr(uploaded, 'file_id', ''))
            + '|' + str(sheet_name))
if st.session_state.get('_file_sig') != file_sig:
    for k in FILTER_KEYS:
        st.session_state.pop(k, None)
    # Settings saved in the link are used only for the first file of a visit (a shared link).
    # Any later upload or sheet change starts from the defaults instead.
    st.session_state['_ignore_qp'] = st.session_state.get('_file_sig') is not None
    st.session_state['_file_sig'] = file_sig
    st.session_state['_qp_applied'] = False
    st.session_state['_qp_data_applied'] = False
    log.info("New file/sheet detected (%s) — filters reset", file_sig)

qp = {} if st.session_state.get('_ignore_qp') else st.query_params
# Settings from a shared link are applied once per file (never override later user choices)
if not st.session_state.get('_qp_data_applied'):
    if qp.get('df') in A_DATE_FORMATS:
        st.session_state['date_format'] = qp.get('df')
    if qp.get('f') in A.FREQ_FACTORS:
        st.session_state['freq_choice'] = qp.get('f')
    st.session_state['_qp_data_applied'] = True

date_format = st.session_state.get('date_format', 'Auto')

try:
    df_all, report = load_clean(file_bytes, uploaded.name, sheet_name, date_format)
except Exception as e:
    log.error("load_clean failed for '%s' sheet='%s': %s", uploaded.name, sheet_name, e, exc_info=True)
    st.error(
        f"Could not read sheet '{sheet_name}' as NAV data. "
        "Please check that the first column holds dates and the other columns hold NAV values"
        + (", or pick another sheet above." if uploaded.name.lower().endswith(('.xlsx', '.xls')) else ".")
    )
    with st.expander("Show technical details"):
        st.code(str(e))
    show_expected_layout()
    st.stop()

# ── Frequency (auto-detected, user can override) ─────────────────────
if not df_all.empty:
    detected_freq, median_gap = A.detect_frequency(df_all.index)
else:
    detected_freq, median_gap = 'Monthly', np.nan

freq_choice = st.session_state.get('freq_choice', 'Auto')
freq_label = detected_freq if freq_choice == 'Auto' else freq_choice
ann_factor = A.FREQ_FACTORS[freq_label]
if freq_choice != 'Auto' and freq_choice != detected_freq:
    report.add_warn(f"Frequency set by hand to **{freq_choice}**, but the data looks **{detected_freq}**. "
                    "Volatility and ratios use your choice.")

# ── Data check box ───────────────────────────────────────────────────
n_warn = len(report.warnings)
if report.errors:
    check_label = "❌ Data check: the file could not be used"
elif n_warn:
    check_label = f"⚠️ Data check: {n_warn} thing(s) to review · Data settings"
else:
    check_label = "✅ Data check passed · Data settings"

with st.expander(check_label, expanded=bool(report.errors or n_warn)):
    s1, s2 = st.columns(2)
    with s1:
        st.selectbox(
            "Date format", A_DATE_FORMATS, key='date_format',
            help="Auto looks at your dates to decide. Pick a format by hand if dates look wrong.",
        )
    with s2:
        st.selectbox(
            "Data frequency", ['Auto'] + list(A.FREQ_FACTORS), key='freq_choice',
            format_func=lambda f: (f"Auto — detected {detected_freq} ({A.FREQ_FACTORS[detected_freq]} periods/yr)"
                                   if f == 'Auto' else f"{f} ({A.FREQ_FACTORS[f]} periods/yr)"),
            help="Used to turn daily/weekly NAVs into month-end values (ratios use monthly returns), "
                 "and for the VaR and target-probability calculations.",
        )
    def _md_to_html(msg: str) -> str:
        """**bold** / *italic* → HTML, since these rows are HTML blocks."""
        msg = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', msg)
        return re.sub(r'\*(.+?)\*', r'<i>\1</i>', msg)

    for css, icon, msgs in (('check-err', '❌', report.errors), ('check-warn', '⚠️', report.warnings),
                            ('check-ok', '✅', report.ok)):
        for msg in msgs:
            md(f'<div class="check-row {css}">{icon} {_md_to_html(msg)}</div>', unsafe_allow_html=True)

if report.errors or df_all.empty:
    st.error("This sheet can't be used as NAV data. The reason is in **Data check** above"
             + (" — or pick another sheet." if isinstance(sheet_name, str) else "."))
    show_expected_layout()
    st.stop()

# File loaded without errors → the format help and sample template are no longer needed
help_slot.empty()

all_cols = df_all.columns.tolist()
data_min, data_max = df_all.index.min().date(), df_all.index.max().date()


# ─────────────────────────────────────────────
# FILTER BAR — applies to every tab
# ─────────────────────────────────────────────
BENCH_NONE = '— None —'
BENCH_UPLOAD = '📤 Upload a benchmark file'
BENCH_HINTS = ('nifty', 'sensex', 'bse', 'index', 'benchmark', 'bench', 'msci', 's&p', 'nse')

# First load for this file: fill defaults, using values from the link if present
if not st.session_state.get('_qp_applied'):
    q_bench = qp.get('b')
    if q_bench in all_cols:
        st.session_state['f_bench'] = q_bench
    elif q_bench == 'upload':
        st.session_state['f_bench'] = BENCH_UPLOAD
    else:
        guess = next((c for c in all_cols if any(h in c.lower() for h in BENCH_HINTS)), None)
        st.session_state['f_bench'] = guess if (guess and len(all_cols) > 1) else BENCH_NONE

    b0 = st.session_state['f_bench']
    opts0 = [c for c in all_cols if c != b0]
    q_ports = [p for p in (qp.get('p') or '').split('|') if p in opts0]
    st.session_state['f_portfolios'] = q_ports or opts0[:5]
    st.session_state['f_all'] = qp.get('all') == '1'

    def _q_date(key, fallback):
        try:
            d = pd.Timestamp(qp.get(key)).date()
            return min(max(d, data_min), data_max)
        except Exception:
            return fallback
    st.session_state['f_start'] = _q_date('s', data_min)
    st.session_state['f_end'] = _q_date('e', data_max)
    st.session_state['f_common'] = qp.get('c') == '1'
    st.session_state['rf_mode'] = 'Enter manually' if qp.get('rfm') == 'f' else 'Upload history'
    try:
        st.session_state['rf_rate'] = float(qp.get('rf', DEFAULT_RF_PCT))
    except ValueError:
        st.session_state['rf_rate'] = DEFAULT_RF_PCT
    st.session_state['_qp_applied'] = True

# Streamlit deletes a widget's value while the widget is hidden (the rate box is hidden in
# 'Upload history' mode), so keep a separate copy and restore the box from it.
if 'rf_rate' not in st.session_state:
    st.session_state['rf_rate'] = st.session_state.get('_rf_rate_saved', DEFAULT_RF_PCT)

def _reset_filters(keys=tuple(FILTER_KEYS)):
    """Clear every filter choice and the settings saved in the link, then rebuild the defaults."""
    for k in keys:
        st.session_state.pop(k, None)
    st.session_state['_qp_applied'] = False
    st.session_state['_qp_data_applied'] = False
    st.session_state['_ignore_qp'] = True
    try:
        st.query_params.clear()
    except Exception as e:
        log.warning("Could not clear query params: %s", e)
    log.info("Filters reset by user")


with st.container(border=True):
    ft_title, ft_reset = st.columns([5, 1])
    with ft_title:
        md('<div class="section-title" style="font-size:15px;margin-top:0">🎛️ Filters '
                    '<span style="font-size:12px;color:#6B85A8;font-weight:400">· apply to every tab</span></div>',
                    unsafe_allow_html=True)
    with ft_reset:
        st.button("↺ Reset filters", key='reset_filters', on_click=_reset_filters, width='stretch',
                  help="Go back to the default choices: first 5 portfolios, full date range, "
                       "guessed benchmark, risk-free rate set to 'Upload history'. Also clears the settings "
                       "saved in the link.")

    fc_port, fc_bench = st.columns([3, 2])

    # Benchmark first (so it can be removed from the portfolio list)
    with fc_bench:
        bench_choice = st.selectbox(
            "Benchmark", [BENCH_NONE] + all_cols + [BENCH_UPLOAD], key='f_bench',
            help="Pick a column from your file, or upload a separate benchmark file "
                 "(first column = Date, second column = index level).",
        )
        bench_full, bench_name = None, None
        if bench_choice == BENCH_UPLOAD:
            bfile = st.file_uploader("Benchmark file (Excel / CSV)", type=['xlsx', 'xls', 'csv'], key='bench_file')
            if bfile is not None:
                b_bytes = bfile.getvalue()
                b_sheet = pick_sheet(b_bytes, bfile.name, "Benchmark sheet", 'bench_sheet')
                try:
                    bdf, brep = load_clean(b_bytes, bfile.name, b_sheet, 'Auto')
                except Exception as e:
                    log.error("Benchmark file failed: %s", e, exc_info=True)
                    bdf, brep = pd.DataFrame(), None
                if bdf.empty:
                    st.error("Could not read the benchmark file. First column = Date, second = index level.")
                else:
                    bcol = bdf.columns[0]
                    if bdf.shape[1] > 1:
                        bcol = st.selectbox("Benchmark column", bdf.columns.tolist(), key='bench_col')
                    bench_full = bdf[bcol].dropna()
                    bench_full = bench_full[bench_full > 0]
                    bench_name = str(bcol)
                    for w in (brep.warnings if brep else [])[:3]:
                        st.caption(f"⚠️ {w}")
            else:
                st.caption("Upload a file to use it as the benchmark.")
        elif bench_choice != BENCH_NONE:
            bench_full = df_all[bench_choice].dropna()
            bench_full = bench_full[bench_full > 0]
            bench_name = bench_choice

    port_options = [c for c in all_cols if c != bench_choice]
    # Keep the saved selection valid when the benchmark changes
    st.session_state['f_portfolios'] = [p for p in st.session_state.get('f_portfolios', []) if p in port_options]

    with fc_port:
        sel_all = st.checkbox(f"Select all {len(port_options)} portfolios", key='f_all')
        selected = st.multiselect(
            "Portfolios", port_options, key='f_portfolios', disabled=sel_all,
            placeholder="Type to search and pick portfolios…",
            help="Pick the portfolios to analyse. Type a name to search.",
        )
        if sel_all:
            selected = port_options

    fd1, fd2, fd3, fd4 = st.columns([1.2, 1.2, 1.3, 2.3])
    with fd1:
        start_d = st.date_input("Start date", key='f_start', min_value=data_min, max_value=data_max,
                                format="DD/MM/YYYY")
    with fd2:
        end_d = st.date_input("End date", key='f_end', min_value=data_min, max_value=data_max,
                              format="DD/MM/YYYY")
    with fd3:
        md('<div style="height:28px"></div>', unsafe_allow_html=True)
        common = st.checkbox(
            "Common period only", key='f_common',
            help="Use only the dates where every selected portfolio (and the benchmark) has data, "
                 "so all numbers cover exactly the same period.",
        )
    with fd4:
        rf_mode = st.radio("Risk-free rate", ['Upload history', 'Enter manually'], key='rf_mode', horizontal=True,
                           help="Used in Sharpe, Sortino, Treynor and Jensen's Alpha. The monthly rate is the "
                                "annual rate ÷ 12.\n\n**Upload history** (recommended): a file with Date + annual "
                                "yield %, e.g. 91-day T-bill yields, so each month uses the rate of that time.\n\n"
                                "**Enter manually**: one fixed annual rate for the whole period.")
        rf_series, rf_note = None, ''
        if rf_mode == 'Enter manually':
            st.number_input("Annual rate (%)", min_value=0.0, max_value=25.0, step=0.25, key='rf_rate',
                            label_visibility='collapsed')
        else:
            rf_file = st.file_uploader("Risk-free history: Date + annual yield (%)", type=['xlsx', 'xls', 'csv'],
                                       key='rf_file', label_visibility='collapsed')
            if rf_file is not None:
                rf_bytes = rf_file.getvalue()
                rf_sheet = pick_sheet(rf_bytes, rf_file.name, "Risk-free sheet", 'rf_sheet')
                try:
                    rf_series, rf_note = A.prepare_rf_series(load_raw(rf_bytes, rf_file.name, rf_sheet))
                except Exception as e:
                    log.error("RF file failed: %s", e, exc_info=True)
                    rf_series, rf_note = None, "Could not read the risk-free file."
                if rf_series is None:
                    st.error(rf_note + f" Using {st.session_state['rf_rate']:.2f}% a year for now — fix the file, "
                             "or choose **Enter manually**.")
                else:
                    st.caption(f"✅ {rf_note}")
            else:
                st.warning(f"📤 Please upload the risk-free history (Date + annual yield %, e.g. T-bill). "
                           f"Until then {st.session_state['rf_rate']:.2f}% a year is used. Don't have a file? "
                           "Choose **Enter manually**.")

st.session_state['_rf_rate_saved'] = st.session_state['rf_rate']
rf_const = st.session_state['rf_rate'] / 100
rf_desc = (f"history ({rf_series.mean()*100:.2f}% avg)" if rf_series is not None
           else f"{rf_const*100:.2f}% fixed")

# ── Save settings in the link so the view can be shared ──────────────
try:
    st.query_params.from_dict({
        'p': '|'.join(selected) if not sel_all else '',
        'all': '1' if sel_all else '0',
        'b': ('upload' if bench_choice == BENCH_UPLOAD else
              '' if bench_choice == BENCH_NONE else bench_choice),
        's': str(start_d), 'e': str(end_d),
        'c': '1' if common else '0',
        'rfm': 'f' if rf_mode == 'Enter manually' else 'h',
        'rf': f"{st.session_state['rf_rate']:g}",
        **({'theme': 'light'} if LIGHT else {}),
        'f': freq_choice, 'df': date_format,
    })
except Exception as e:   # never let link syncing break the app
    log.warning("Could not update query params: %s", e)

# ── Validate filters ─────────────────────────────────────────────────
if not selected:
    st.info("👆 Pick at least one portfolio in **Filters** to see results.")
    st.stop()
if start_d >= end_d:
    st.error("Start date must be before end date.")
    st.stop()

start_ts, end_ts = pd.Timestamp(start_d), pd.Timestamp(end_d)

# Benchmark aligned to the portfolio dates (last known level on each date)
bench = None
if bench_full is not None and len(bench_full) >= 3:
    if bench_name in all_cols:
        bench_aligned = df_all[bench_name]
    else:
        u = bench_full.reindex(bench_full.index.union(df_all.index)).sort_index().ffill()
        bench_aligned = u.reindex(df_all.index)
        bench_aligned[(df_all.index < bench_full.index.min()) | (df_all.index > bench_full.index.max())] = np.nan
        b_freq, _ = A.detect_frequency(bench_full.index)
        if A.FREQ_FACTORS[b_freq] < ann_factor:
            st.warning(f"The benchmark file is **{b_freq}** but your NAVs are **{freq_label}**. "
                       "The benchmark level is carried forward between its dates, so short-term "
                       "benchmark numbers (beta, tracking error) are less reliable.")
    bench_aligned = bench_aligned.copy()
    bench_aligned.name = bench_name
elif bench_choice not in (BENCH_NONE, BENCH_UPLOAD) and bench_full is not None:
    st.warning(f"Benchmark '{bench_choice}' has too few values to use.")

df = df_all.loc[start_ts:end_ts, selected].copy()
if bench_full is not None and len(bench_full) >= 3:
    bench = bench_aligned.loc[start_ts:end_ts]

# Common period: dates where every selected series has data
starts = {p: df[p].first_valid_index() for p in selected}
ends = {p: df[p].last_valid_index() for p in selected}
no_data = [p for p in selected if starts[p] is None or df[p].dropna().shape[0] < 3]
if no_data:
    st.warning(f"No (or too little) data in the selected dates for: {', '.join(no_data[:8])}"
               f"{' …' if len(no_data) > 8 else ''}. They are left out.")
portfolios = [p for p in selected if p not in no_data]
if not portfolios:
    st.error("None of the selected portfolios has data between these dates. Change the dates or portfolios.")
    st.stop()
df = df[portfolios]

if common:
    s_list = [starts[p] for p in portfolios]
    e_list = [ends[p] for p in portfolios]
    if bench is not None and bench.first_valid_index() is not None:
        s_list.append(bench.first_valid_index())
        e_list.append(bench.last_valid_index())
    cs, ce = max(s_list), min(e_list)
    if cs >= ce:
        st.error("The selected portfolios have no dates in common. Untick 'Common period only' or change the selection.")
        st.stop()
    df = df.loc[cs:ce]
    if bench is not None:
        bench = bench.loc[cs:ce]
    st.caption(f"📅 Common period: {cs.strftime('%d %b %Y')} → {ce.strftime('%d %b %Y')}")
else:
    distinct_starts = {starts[p].strftime('%b %Y') for p in portfolios}
    if len(distinct_starts) > 1:
        latest = max(portfolios, key=lambda p: starts[p])
        st.info(f"ℹ️ The selected portfolios cover different periods (e.g. **{latest}** starts in "
                f"{starts[latest].strftime('%b %Y')}). Their numbers are not like-for-like — tick "
                "**Common period only** to compare them over the same dates.")

df = df.dropna(how='all')
view_end = df.index.max()
log.info("Filters applied: portfolios=%d bench=%s dates=[%s → %s] common=%s rf=%s freq=%s",
         len(portfolios), bench_name, df.index.min().date(), view_end.date(), common, rf_desc, freq_label)

BENCH_COLOR = '#64748B' if LIGHT else '#94A3B8'


def M(nav: pd.Series) -> dict:
    """compute_metrics with the current frequency and risk-free settings."""
    return A.compute_metrics(nav, ann_factor, rf_const, rf_series)


def add_bench_trace(fig, series: pd.Series, hover_fmt: str):
    """Grey dashed benchmark line on a chart."""
    if series is None or series.dropna().empty:
        return
    s = series.dropna()
    fig.add_trace(go.Scatter(
        x=s.index, y=s.values, name=f"{bench_name} (Benchmark)",
        line=dict(color=BENCH_COLOR, width=1.6, dash='dash'), mode='lines',
        hovertemplate=f'<b>{bench_name}</b><br>%{{x|%b %Y}}<br>{hover_fmt}<extra></extra>',
    ))


# ─────────────────────────────────────────────
# FACTSHEET DOWNLOAD (PDF, internal use) — visible box right under the Filters
# ─────────────────────────────────────────────
with st.expander("📄 Download factsheets  ·  PDF / Risk return profile (Word) · internal use · uses the Filters above"):
    @st.fragment
    def _frag_factsheets():
        """Re-runs on its own when a widget inside it changes, instead of the whole page."""
        fs_which = st.radio("Portfolios", [f'All selected portfolios ({len(portfolios)})', 'Choose portfolios'],
                            key='fs_which', horizontal=True)
        if fs_which.startswith('All'):
            fs_ports = list(portfolios)
        else:
            # keep the saved choice valid when the Filters selection changes
            st.session_state['fs_ports'] = [p for p in st.session_state.get('fs_ports', []) if p in portfolios]
            fs_ports = st.multiselect("Factsheets for", portfolios, key='fs_ports',
                                      placeholder="Pick one or more portfolios…",
                                      help="Only portfolios selected in Filters are listed here.")

        fs_c1, fs_c2 = st.columns([2, 1])
        with fs_c1:
            fs_mode = st.radio("Format", ['One PDF with all chosen portfolios', 'ZIP with one PDF per portfolio',
                                          'Risk return profile (Word)'],
                               key='fs_mode', horizontal=True,
                               help="PDF: with a single portfolio, both PDF options give one PDF named after it. "
                                    "Each factsheet is 2 pages; benchmark figures cover the same dates as that "
                                    "portfolio; VaR uses the confidence set in the VaR & CVaR tab (95% by default).\n\n"
                                    "Risk return profile: one Word table comparing each scheme with the benchmark, "
                                    "from each scheme's own first NAV (inception) to the End date in Filters. "
                                    "The benchmark is measured from that same start for each scheme.")
        is_rrp = fs_mode.startswith('Risk return')
        if is_rrp:
            st.caption("Risk return profile ignores the Start date in Filters: every scheme runs from its own "
                       "inception to the End date, and its benchmark column starts on the same date."
                       + ("" if bench is not None else " No benchmark is set, so benchmark columns will show '-'."))
        if len(fs_ports) > 20:
            st.warning(f"{len(fs_ports)} portfolios chosen — building may take a minute.")

        fs_conf = 0.99 if st.session_state.get('var_conf') == '99%' else 0.95
        fs_ret_t, fs_ex_t = TARGET_RET_PCT, TARGET_EXCESS_PCT
        fs_sig = (tuple(fs_ports), str(df.index.min()), str(view_end), bench_name, rf_desc, fs_conf,
                  fs_mode, freq_label, file_sig, fs_ret_t, fs_ex_t)
        with fs_c2:
            md('<div style="height:28px"></div>', unsafe_allow_html=True)
            build_fs = st.button("Build risk return profile" if is_rrp else "Build factsheets", key='fs_build',
                                 width='stretch', disabled=not fs_ports)

        if not fs_ports:
            st.caption("Pick at least one portfolio to build factsheets.")
        if build_fs and fs_ports and is_rrp:
            try:
                import riskreturn as RR
                with st.spinner(f"Building risk return profile for {len(fs_ports)} scheme(s)…"):
                    data, fname = RR.build_risk_return_docx(
                        [{'name': p, 'nav_full': df_all[p], 'bench_full': bench_full} for p in fs_ports],
                        bench_name if bench is not None else 'Benchmark', view_end, ann_factor,
                        rf_const, rf_series, rf_desc)
                st.session_state['fs_file'] = (
                    fs_sig, data, fname,
                    'application/vnd.openxmlformats-officedocument.wordprocessingml.document')
                log.info("Risk return profile built: %s (%d bytes)", fname, len(data))
            except ImportError as e:
                log.error("Risk return module could not load: %s", e, exc_info=True)
                missing = getattr(e, 'name', None) or str(e)
                if missing == 'riskreturn':
                    st.error("The file **riskreturn.py** is missing next to the app. "
                             "Add it to the project folder (and push it to GitHub for the live app).")
                else:
                    pkg = 'python-docx' if missing == 'docx' else missing
                    st.error(f"The risk return profile needs the **{pkg}** package. Install it with "
                             f"`python -m pip install {pkg}` (add it to requirements.txt for the live app), "
                             "then restart the app.")
            except Exception as e:
                log.error("Risk return profile build failed: %s", e, exc_info=True)
                st.error("Could not build the risk return profile. See the technical details below.")
                with st.expander("Show technical details"):
                    st.code(str(e))
        elif build_fs and fs_ports:
            try:
                import factsheet as FS
            except ImportError as e:
                log.error("Factsheet module could not load: %s", e, exc_info=True)
                missing = getattr(e, 'name', None) or str(e)
                if missing == 'factsheet':
                    st.error("The file **factsheet.py** is missing next to the app. "
                             "Add it to the project folder (and push it to GitHub for the live app).")
                else:
                    st.error(f"Factsheets need the **{missing}** package. Install it with "
                             f"`python -m pip install {missing}` (add it to requirements.txt for the live app), "
                             "then restart the app.")
            else:
                tol = 7 if np.isnan(median_gap) else max(7.0, 1.5 * median_gap)
                items = [{'name': p, 'nav': df[p], 'nav_full': df_all[p]} for p in fs_ports]
                ctx = {
                    'bench': bench, 'bench_full': bench_full, 'bench_name': bench_name,
                    'ann_factor': ann_factor, 'freq_label': freq_label,
                    'rf_const': rf_const, 'rf_series': rf_series, 'rf_desc': rf_desc,
                    'conf': fs_conf, 'tolerance_days': tol,
                    'ret_target': fs_ret_t / 100, 'ex_target': fs_ex_t / 100,
                }
                with st.spinner(f"Building {len(items)} factsheet(s)…"):
                    try:
                        data, fname, mime = FS.build_factsheets(
                            items, ctx, 'zip' if fs_mode.startswith('ZIP') else 'single')
                        st.session_state['fs_file'] = (fs_sig, data, fname, mime)
                        log.info("Factsheets built: %s (%d bytes)", fname, len(data))
                    except Exception as e:
                        log.error("Factsheet build failed: %s", e, exc_info=True)
                        st.error("Could not build the factsheets. See the technical details below.")
                        with st.expander("Show technical details"):
                            st.code(str(e))

        fs_ready = st.session_state.get('fs_file')
        if fs_ready and fs_ready[0] == fs_sig:
            st.download_button(f"⬇️ Download {fs_ready[2]}", data=fs_ready[1], file_name=fs_ready[2],
                               mime=fs_ready[3], key='fs_download', type='primary')
            st.caption("Internal use only — please don't share outside Multi-Act.")
        elif fs_ready:
            st.caption("Filters or format have changed since the last build — click the build button again.")
    _frag_factsheets()


# ─────────────────────────────────────────────
# STATUS BAR
# ─────────────────────────────────────────────
log.debug("Rendering status bar metrics")
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.metric("Portfolios", f"{len(portfolios)} of {len(port_options)}")
with c2:
    st.metric("Observations", f"{len(df):,}")
with c3:
    st.metric("Start Date", df.index.min().strftime('%d %b %Y'))
with c4:
    st.metric("End Date", view_end.strftime('%d %b %Y'))
with c5:
    st.metric("Frequency", freq_label.replace(' (trading days)', '').replace(' (calendar days)', ' (cal.)'))

md("---")


@st.cache_data(show_spinner=False)
def risk_numbers(nav: pd.Series, af: int, conf: float, block, version: int = 3) -> dict:
    """Monte Carlo VaR / CVaR (stationary block bootstrap) for one series, cached per series and settings."""
    return A.monte_carlo_var(nav, af, conf, block=block)


# ─────────────────────────────────────────────
# MAIN TABS
# ─────────────────────────────────────────────
log.debug("Rendering main tab layout")
tab_summary, tab_perf, tab_nav, tab_dd, tab_yearly, tab_rstd, tab_rsharpe, tab_rcagr, tab_robust, tab_risk, tab_dist = st.tabs([
    "📋 Summary",
    "📈 Performance",
    "📉 NAV Curve",
    "🔻 Drawdown",
    "📅 Yearly Returns",
    "〰 Rolling Std",
    "⚡ Rolling Sharpe",
    "🚀 Rolling CAGR",
    "🛡️ Robustness Analysis",
    "⚠️ VaR & CVaR",
    "🔔 Distribution",
])

# ══════════════════════════════════════════════
# TAB 1 — SUMMARY
# ══════════════════════════════════════════════
with tab_summary:
    log.info("TAB: Summary — rendering portfolio summary cards")
    md('<div class="section-title">Data Summary</div>', unsafe_allow_html=True)
    how_to('summary')
    md(
        f'<div class="section-sub">{len(portfolios)} portfolios · {len(df)} observations · {freq_label} data</div>',
        unsafe_allow_html=True,
    )

    cols = st.columns(min(len(portfolios), 4))
    for i, p in enumerate(portfolios):
        nav = df[p].dropna()
        total_ret = (nav.iloc[-1] / nav.iloc[0] - 1) * 100
        log.debug("Summary card '%s': start_nav=%.2f end_nav=%.2f total_ret=%.2f%%",
                  p, nav.iloc[0], nav.iloc[-1], total_ret)
        color = PALETTE[i % len(PALETTE)]
        with cols[i % len(cols)]:
            sign = '+' if total_ret >= 0 else ''
            md(f"""
            <div style="background:#0F1A2E;border:1px solid #1A2B45;border-top:3px solid {color};
                        border-radius:12px;padding:16px;margin-bottom:12px">
              <div style="font-family:'Syne',sans-serif;font-weight:700;color:{color};margin-bottom:10px">{p}</div>
              <div style="display:flex;justify-content:space-between;font-size:12px;padding:3px 0;border-bottom:1px solid #1A2B45">
                <span style="color:#6B85A8">Start NAV</span>
                <span style="font-family:'Space Mono';color:#E2EAF4">{nav.iloc[0]:.2f}</span>
              </div>
              <div style="display:flex;justify-content:space-between;font-size:12px;padding:3px 0;border-bottom:1px solid #1A2B45">
                <span style="color:#6B85A8">End NAV</span>
                <span style="font-family:'Space Mono';color:#E2EAF4">{nav.iloc[-1]:.2f}</span>
              </div>
              <div style="display:flex;justify-content:space-between;font-size:12px;padding:3px 0;border-bottom:1px solid #1A2B45">
                <span style="color:#6B85A8">Total Return</span>
                <span style="font-family:'Space Mono';color:{'#00E5A0' if total_ret >= 0 else '#FF4E6A'}">{sign}{total_ret:.2f}%</span>
              </div>
              <div style="display:flex;justify-content:space-between;font-size:12px;padding:3px 0">
                <span style="color:#6B85A8">Valid Obs</span>
                <span style="font-family:'Space Mono';color:#E2EAF4">{len(nav)}</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Trailing returns ──────────────────────────────────────────────
    md("---")
    md('<div class="section-title" style="font-size:15px">Trailing Returns</div>', unsafe_allow_html=True)
    md(
        f'<div class="section-sub">As of {view_end.strftime("%d %b %Y")} (the end date in Filters) · '
        'Periods over 1 year are annualised (CAGR) · "Since Inception" starts at each portfolio\'s '
        'first NAV in the file</div>',
        unsafe_allow_html=True,
    )
    tol_days = 7 if np.isnan(median_gap) else max(7.0, 1.5 * median_gap)
    trail = {p: A.trailing_returns(df_all[p], view_end, tol_days) for p in portfolios}
    if bench is not None:
        trail[f"{bench_name} (Benchmark)"] = A.trailing_returns(bench_full, view_end, tol_days)
    trail_df = pd.DataFrame(trail).T[[k for k, _ in A.TRAILING]]
    trail_df.index.name = 'Portfolio'
    show_table(
        text_table(trail_df, lambda x: f"{x*100:+.2f}%"),
        width='stretch',
    )
    st.caption("— means the portfolio does not have enough history for that period.")

    pv_title, pv_choice = st.columns([3, 2])
    with pv_choice:
        preview_side = st.radio("Show", ['First 10 rows', 'Last 10 rows'], key='preview_side',
                                horizontal=True, label_visibility='collapsed')
    with pv_title:
        md(f"**Data Preview ({preview_side.lower()})**")
    preview_df = (df.head(10) if preview_side == 'First 10 rows' else df.tail(10)).round(2)
    preview_df.index = preview_df.index.strftime('%d %b %Y')
    show_table(
        text_table(preview_df, lambda x: f"{x:.2f}"),
        width='stretch',
    )
    log.debug("TAB Summary: complete")


# ══════════════════════════════════════════════
# TAB 2 — PERFORMANCE
# ══════════════════════════════════════════════
with tab_perf:
    log.info("TAB: Performance — computing metrics for %d portfolios", len(portfolios))
    md('<div class="section-title">Performance Measures</div>', unsafe_allow_html=True)
    how_to('performance')
    md(
        f'<div class="section-sub">{df.index.min().strftime("%d %b %Y")} → {view_end.strftime("%d %b %Y")} · '
        f'Risk-free: {rf_desc} · {freq_label} data ({ann_factor} periods/yr)'
        f'{" · Benchmark: " + bench_name if bench is not None else ""} · '
        'Hover over a metric name to see what it means</div>',
        unsafe_allow_html=True,
    )

    # ── Metrics for each portfolio (and the benchmark itself) ────────
    all_metrics = {p: M(df[p]) for p in portfolios}
    rel_metrics = ({p: A.benchmark_metrics(df[p], bench, ann_factor, rf_const, rf_series) for p in portfolios}
                   if bench is not None else {})
    si_cagr = {p: A.since_inception_cagr(df_all[p], view_end) for p in portfolios}

    cols_order = list(portfolios)
    bench_col = None
    if bench is not None:
        bench_col = f"{bench_name} (Benchmark)"
        all_metrics[bench_col] = M(bench)
        si_cagr[bench_col] = A.since_inception_cagr(bench_full, view_end)
        cols_order.append(bench_col)

    def _period(m):
        return f"{m['start_date'].strftime('%b %Y')} – {m['end_date'].strftime('%b %Y')} ({m['years']:.2f} yrs)"

    def _capture_ratio(r):
        up, dn = r.get('up_capture'), r.get('down_capture')
        if up is None or dn is None or pd.isna(up) or pd.isna(dn):
            return '—'
        if dn <= 0:
            return 'n/m'          # portfolio rose on average in the benchmark's down months
        return f"{up / dn:.2f}"

    # (label, tooltip key, function of metrics dict) — absolute metrics, all columns
    abs_rows = [
        ('Period', 'Period', _period),
        ('CAGR (selected period)', 'CAGR (selected period)', lambda m: fmt_pct(m['cagr'])),
        ('CAGR since inception', 'CAGR since inception', None),
        ('Annual Std Dev', 'Annual Std Dev', lambda m: fmt_pct(m['ann_std'])),
        ('Coefficient of Variation', 'Coefficient of Variation', lambda m: fmt_val(m['cv'])),
        ('Sharpe Ratio', 'Sharpe Ratio', lambda m: fmt_val(m['sharpe'])),
        ('Sortino Ratio', 'Sortino Ratio', lambda m: fmt_val(m['sortino'])),
        ('Max Drawdown', 'Max Drawdown', lambda m: fmt_pct(m['max_dd'])),
        ('Calmar Ratio', 'Calmar Ratio', lambda m: fmt_val(m['calmar'])),
    ]
    table_rows = []
    for label, tip, fn in abs_rows:
        if fn is None:
            cells = [fmt_pct(si_cagr.get(c)) for c in cols_order]
        else:
            cells = [fn(all_metrics[c]) if all_metrics.get(c) else '—' for c in cols_order]
        table_rows.append((label, METRIC_TIPS[tip], cells))

    # Monte Carlo VaR / CVaR, 12-month holding period, block length Auto (confidence from the VaR & CVaR tab)
    perf_conf_lbl = st.session_state.get('var_conf', '95%')
    perf_conf = 0.99 if perf_conf_lbl == '99%' else 0.95
    perf_var_src = {p: df[p] for p in portfolios}
    if bench_col:
        perf_var_src[bench_col] = bench
    perf_mc = {c: risk_numbers(perf_var_src[c], ann_factor, perf_conf, 'auto') for c in cols_order}
    h12 = 12 if 12 in A.HORIZON_MONTHS else A.HORIZON_MONTHS[-1]
    for key, lbl in (('var', 'VaR'), ('cvar', 'CVaR')):
        table_rows.append((
            f"{lbl} {perf_conf_lbl}", METRIC_TIPS[f"{lbl} (12M, Monte Carlo)"],
            [fmt_pct(perf_mc[c]['res'].get(h12, {}).get(key, np.nan)) for c in cols_order],
        ))

    if bench is not None:
        rel_rows = [
            ('Benchmark CAGR (same dates)', lambda r: fmt_pct(r['bench_cagr'])),
            ('Beta', lambda r: fmt_val(r['beta'])),
            ('Tracking Error', lambda r: fmt_pct(r['te'])),
            ('Information Ratio', lambda r: fmt_val(r['ir'])),
            ('Capture Ratio', _capture_ratio),
        ]
        for label, fn in rel_rows:
            cells = [fn(rel_metrics[c]) if rel_metrics.get(c) else '—' for c in portfolios] + ['—']
            table_rows.append((label, METRIC_TIPS[label], cells))

    # ── Return targets: probabilities from rolling 12-month returns (Historical + Monte Carlo) ──
    ret_t, ex_t = TARGET_RET_PCT, TARGET_EXCESS_PCT      # fixed targets (%)
    t_outs = {p: target_12m(df[p], bench, ann_factor) for p in portfolios}
    if bench is not None:
        t_outs[bench_col] = target_12m(bench, None, ann_factor)
    t_probs = {c: A.target_probabilities(o, ret_t / 100, ex_t / 100) for c, o in t_outs.items()}

    def _pct2(v):
        return '—' if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2%}"

    def _spct2(v):
        return '—' if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.2%}"

    first_prob_row = f"P(12M return > {ret_t:.2f}%) · Historical"
    for meth, mlabel in (('hist', 'Historical'), ('mc', 'Monte Carlo')):
        table_rows.append((f"P(12M return > {ret_t:.2f}%) · {mlabel}", TARGET_TIPS[f'p_ret_{meth}'].format(t=ret_t),
                           [_pct2(t_probs[c][meth]['p_ret']) for c in cols_order]))
    if bench is not None:
        for meth, mlabel in (('hist', 'Historical'), ('mc', 'Monte Carlo')):
            table_rows.append((f"P(excess > {ex_t:.2f}%) · {mlabel}", TARGET_TIPS[f'p_ex_{meth}'].format(t=ex_t),
                               [_pct2(t_probs[c][meth]['p_excess']) for c in portfolios] + ['—']))
        for meth, mlabel in (('hist', 'Historical'), ('mc', 'Monte Carlo')):
            table_rows.append((f"Avg 12M return when excess > {ex_t:.2f}% · {mlabel}",
                               TARGET_TIPS[f'avg_{meth}'].format(t=ex_t),
                               [_spct2(t_probs[c][meth]['avg_ret_when_excess']) for c in portfolios] + ['—']))

    col_colors = [PALETTE[i % len(PALETTE)] for i in range(len(portfolios))] + ([BENCH_COLOR] if bench_col else [])
    md(metrics_html_table(table_rows, cols_order, col_colors,
                                   section_break_before={'Benchmark CAGR (same dates)', first_prob_row}),
                unsafe_allow_html=True)

    if bench is not None:
        st.caption("Benchmark rows use only the dates where both the portfolio and the benchmark have values. "
                   "n/m = not meaningful: the portfolio rose on average in the benchmark's down months.")
    st.caption(
        "P(…) rows use rolling 12-month returns. Historical = windows starting on every date in the data "
        "(portfolio and benchmark over the same dates; they overlap heavily — "
        + " · ".join(f"{c}: {t_outs[c]['hist_windows']:,} windows ≈ {t_outs[c]['hist_separate']} separate years"
                     for c in portfolios)
        + "). Monte Carlo = 10,000 simulated 12-month periods from blocks of real consecutive months."
    )


    with st.expander("ℹ️ All metrics and formulas in one table"):
        md(METRIC_GLOSSARY)

    md("---")

    # ── Quick reference cards ─────────────────────────────────────────
    md('<div class="section-title" style="font-size:15px">Quick Reference</div>', unsafe_allow_html=True)
    qcols = st.columns(min(len(portfolios), 5))
    for i, p in enumerate(portfolios):
        m = all_metrics.get(p, {})
        if not m:
            log.warning("Performance tab quick-reference: no metrics for '%s' — skipped", p)
            continue
        color = PALETTE[i % len(PALETTE)]
        cagr_val = m['cagr'] * 100
        sign = '+' if cagr_val >= 0 else ''
        with qcols[i % len(qcols)]:
            md(f"""
            <div style="background:#0F1A2E;border:1px solid #1A2B45;border-top:2px solid {color};
                        border-radius:10px;padding:14px;text-align:center;margin-bottom:10px">
              <div style="font-size:11px;color:{color};text-transform:uppercase;letter-spacing:0.07em;margin-bottom:6px">{p}</div>
              <div style="font-family:'Space Mono';font-size:18px;font-weight:700;
                          color:{'#00E5A0' if cagr_val >= 0 else '#FF4E6A'}">{sign}{cagr_val:.2f}%</div>
              <div style="font-size:11px;color:#6B85A8;font-family:'Space Mono'">Sharpe: {fmt_val(m.get('sharpe'))}</div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 3 — NAV CURVE
# ══════════════════════════════════════════════
with tab_nav:
    @st.fragment
    def _frag_nav():
        """Re-runs on its own when a widget inside it changes, instead of the whole page."""
        log.info("TAB: NAV Curve — rendering NAV chart")
        md('<div class="section-title">NAV Curves</div>', unsafe_allow_html=True)
        how_to('nav')

        rebase = st.checkbox(
            "Rebase to 100 at the start", key='nav_rebase', value=bench is not None,
            help="Start every line at 100 so portfolios and the benchmark can be compared directly.",
        )

        def _prep(s: pd.Series) -> pd.Series:
            s = s.dropna()
            s = s[s > 0]
            return s / s.iloc[0] * 100 if (rebase and len(s)) else s

        fig = go.Figure()
        for i, p in enumerate(portfolios):
            nav = _prep(df[p])
            fig.add_trace(go.Scatter(
                x=nav.index, y=nav.values,
                name=p,
                line=dict(color=PALETTE[i % len(PALETTE)], width=1.8),
                mode='lines',
                hovertemplate=f'<b>{p}</b><br>%{{x|%d %b %Y}}<br>NAV: %{{y:.2f}}<extra></extra>',
            ))
        if bench is not None:
            add_bench_trace(fig, _prep(bench), 'Level: %{y:.2f}')

        apply_layout(fig, yaxis_title='NAV (rebased to 100)' if rebase else 'NAV Value')
        fig.update_xaxes(tickformat='%b %Y')
        show_chart(fig, width='stretch')
        if bench is not None and not rebase:
            st.caption("Tip: tick *Rebase to 100* — the benchmark is an index level, so it is on a different scale.")
        log.info("NAV Curve tab: chart rendered")
    _frag_nav()


# ══════════════════════════════════════════════
# TAB 4 — DRAWDOWN
# ══════════════════════════════════════════════
with tab_dd:
    log.info("TAB: Drawdown — computing and rendering drawdown chart")
    md('<div class="section-title">Drawdown</div>', unsafe_allow_html=True)
    how_to('drawdown')
    md(
        '<div class="section-sub">Peak-to-trough decline · Max drawdown point marked with ✱</div>',
        unsafe_allow_html=True,
    )

    fig = go.Figure()
    for i, p in enumerate(portfolios):
        nav = df[p].dropna()
        nav = nav[nav > 0]          # guard against zero/negative NAV values
        rolling_max = nav.cummax()
        # Express drawdown in percentage; clip at 0 to avoid rounding artefacts above the peak
        dd = ((nav - rolling_max) / rolling_max * 100).clip(upper=0)
        color = PALETTE[i % len(PALETTE)]

        max_dd_idx = dd.idxmin()
        max_dd_val = dd.min()
        log.info("Drawdown tab '%s': max_dd=%.2f%% at %s", p, max_dd_val, max_dd_idx)

        # Main drawdown line
        fig.add_trace(go.Scatter(
            x=dd.index, y=dd.values,
            name=p,
            legendgroup=p,
            line=dict(color=color, width=1.8),
            mode='lines',
            hovertemplate=f'<b>{p}</b><br>%{{x|%b %Y}}<br>Drawdown: %{{y:.2f}}%<extra></extra>',
        ))

        # Asterisk marker at the maximum drawdown point
        # (shares legendgroup so it hides/shows with the main line)
        fig.add_trace(go.Scatter(
            x=[max_dd_idx], y=[max_dd_val],
            name=p,
            legendgroup=p,
            showlegend=False,
            mode='markers+text',
            marker=dict(color='#FF4E6A', size=14, symbol='asterisk', line=dict(color='#FF4E6A', width=2.5)),
            text=[f"{max_dd_val:.2f}%"],
            textposition='bottom center',
            textfont=dict(color='#FF4E6A', size=9, family='Space Mono'),
            hovertemplate=f'<b>{p} Max DD</b><br>%{{x|%b %Y}}<br>%{{y:.2f}}%<extra></extra>',
        ))

    if bench is not None:
        b_nav = bench.dropna()
        b_nav = b_nav[b_nav > 0]
        add_bench_trace(fig, ((b_nav - b_nav.cummax()) / b_nav.cummax() * 100).clip(upper=0),
                        'Drawdown: %{y:.2f}%')

    apply_layout(fig, yaxis_title='Drawdown (%)')
    fig.update_xaxes(tickformat='%b %Y')
    # Thin dotted zero-line for reference (not the same as the series zero)
    fig.add_hline(y=0, line_dash='dot', line_color='rgba(255,255,255,0.1)', line_width=1)
    show_chart(fig, width='stretch')

    # ── Max Drawdown Summary Table ────────────────────────────────────
    md("**Max Drawdown Summary**")
    dd_rows = []
    dd_series = {p: df[p] for p in portfolios}
    if bench is not None:
        dd_series[f"{bench_name} (Benchmark)"] = bench
    for p, nav in dd_series.items():
        nav = nav.dropna()
        nav = nav[nav > 0]
        rolling_max = nav.cummax()
        dd = ((nav - rolling_max) / rolling_max).clip(upper=0)
        max_dd = dd.min()
        max_dd_date = dd.idxmin()

        peak_before = rolling_max.loc[max_dd_date]
        after = nav.loc[max_dd_date:]
        recovered = after[after >= peak_before]
        days = f"{(recovered.index[0] - max_dd_date).days:,}" if len(recovered) > 0 else 'Not recovered'

        log.debug("Drawdown summary '%s': max_dd=%.2f%% days_to_recover=%s", p, max_dd * 100, days)
        dd_rows.append({
            'Portfolio': p,
            'Max Drawdown': f"{max_dd*100:.2f}%",
            'Date of Max DD': max_dd_date.strftime('%d %b %Y'),
            'Days to Recover': days,
        })

    show_table(pd.DataFrame(dd_rows).set_index('Portfolio'), width='stretch')
    st.caption("Days to Recover = calendar days from the lowest point until the NAV got back to its previous peak.")

    md("---")

    # ── Schemes during the benchmark's 5 worst drawdowns ─────────────
    md('<div class="section-title" style="font-size:15px">How the schemes did in the benchmark\'s '
                '5 worst falls</div>', unsafe_allow_html=True)
    if bench is None:
        st.info("👆 Pick a **Benchmark** in Filters to see how each scheme did during the benchmark's worst falls.")
    else:
        md(
            f'<div class="section-sub">For each of {bench_name}\'s 5 deepest falls (peak → lowest point), '
            'the scheme\'s return over exactly the same dates, and how long it took to get back.</div>',
            unsafe_allow_html=True,
        )
        cmp_eps = A.benchmark_drawdown_comparison(bench, {p: df[p] for p in portfolios}, n=5)
        if not cmp_eps:
            st.info("The benchmark had no falls in the selected dates.")
        else:
            ep_labels = [f"#{k + 1} · {e['peak']:%b %Y} → {e['trough']:%b %Y}" for k, e in enumerate(cmp_eps)]

            # Grouped bars: benchmark vs schemes in each episode
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=ep_labels, y=[e['bench_fall'] for e in cmp_eps], name=f"{bench_name} (Benchmark)",
                marker_color=BENCH_COLOR,
                hovertemplate=f'<b>{bench_name}</b><br>%{{x}}<br>Fall: %{{y:.2%}}<extra></extra>',
            ))
            for i, p in enumerate(portfolios):
                fig.add_trace(go.Bar(
                    x=ep_labels, y=[e['ports'][p]['fall'] for e in cmp_eps], name=p,
                    marker_color=PALETTE[i % len(PALETTE)],
                    hovertemplate=f'<b>{p}</b><br>%{{x}}<br>Return: %{{y:.2%}}<extra></extra>',
                ))
            apply_layout(fig, yaxis_title='Return from benchmark peak to low')
            fig.update_layout(barmode='group', yaxis_tickformat='.2%', hovermode='closest', height=420,
                              legend=dict(orientation='h', y=-0.22, x=0.5, xanchor='center', yanchor='top'),
                              margin=dict(l=60, r=30, t=30, b=110))
            fig.add_hline(y=0, line_color='rgba(255,255,255,0.25)', line_width=1)
            show_chart(fig, width='stretch')

            # Tables: return during the fall, and days to recover
            fall_tbl = pd.DataFrame(
                {f"{bench_name} (Benchmark)": [e['bench_fall'] for e in cmp_eps],
                 **{p: [e['ports'][p]['fall'] for e in cmp_eps] for p in portfolios}},
                index=ep_labels)
            fall_tbl.index.name = 'Benchmark fall'

            def _days_txt(v):
                if v is None:
                    return 'Not recovered'
                if isinstance(v, float) and np.isnan(v):
                    return '—'
                return f"{int(v):,}"

            days_tbl = pd.DataFrame(
                {f"{bench_name} (Benchmark)": [_days_txt(e['bench_days']) for e in cmp_eps],
                 **{p: [_days_txt(e['ports'][p]['days']) for e in cmp_eps] for p in portfolios}},
                index=ep_labels)
            days_tbl.index.name = 'Benchmark fall'

            def _shade_vs_bench(row):
                """Green when the scheme fell less than the benchmark, red when it fell more."""
                b = row.iloc[0]
                out = ['']
                for v in row.iloc[1:]:
                    if pd.isna(v) or pd.isna(b):
                        out.append('')
                    elif v > b:
                        out.append('background-color: rgba(0,229,160,0.14);')
                    elif v < b:
                        out.append('background-color: rgba(255,78,106,0.16);')
                    else:
                        out.append('')
                return out

            md("**Return during each fall** — green = fell less than the benchmark, red = fell more")
            show_table(text_table(fall_tbl, lambda x: f"{x:+.2%}", _shade_vs_bench, axis=1), width='stretch')
            md("**Days to recover**")
            show_table(days_tbl, width='stretch')
            st.caption(
                "Return = scheme's NAV on the benchmark's low date ÷ its NAV on the benchmark's peak date − 1. "
                "Days to recover = calendar days from the benchmark's low date until the scheme was back at its own "
                "NAV on the peak date (0 = it never fell below it). For the benchmark: days until it regained its peak. "
                "— = the scheme had no NAVs for those dates."
            )

    log.info("Drawdown tab: complete")


# ══════════════════════════════════════════════
# TAB 5 — ROLLING STD
# ══════════════════════════════════════════════
with tab_rstd:
    @st.fragment
    def _frag_rstd():
        """Re-runs on its own when a widget inside it changes, instead of the whole page."""
        log.info("TAB: Rolling Std — rendering rolling volatility chart")
        md('<div class="section-title">Rolling Volatility (Annualised Std Dev)</div>', unsafe_allow_html=True)
        how_to('rstd')

        std_window = st.slider(
            "Rolling Window (months)", min_value=6, max_value=60, value=39, step=1, key='std_window'
        )
        log.debug("Rolling Std tab: window=%d months", std_window)

        fig = go.Figure()
        for i, p in enumerate(portfolios):
            rs = A.rolling_metric(df[p], std_window, 'std', ann_factor)
            if rs.empty:
                log.warning("Rolling Std tab: no data for '%s' with window=%d — trace skipped", p, std_window)
                continue
            log.debug("Rolling Std tab: '%s' → %d data-points", p, len(rs))
            fig.add_trace(go.Scatter(
                x=rs.index, y=rs.values,
                name=p,
                line=dict(color=PALETTE[i % len(PALETTE)], width=1.8),
                mode='lines',
                hovertemplate=f'<b>{p}</b><br>%{{x|%b %Y}}<br>Ann. Std: %{{y:.2f}}%<extra></extra>',
            ))

        if bench is not None:
            add_bench_trace(fig, A.rolling_metric(bench, std_window, 'std', ann_factor), 'Ann. Std: %{y:.2f}%')
        apply_layout(fig, yaxis_title='Ann. Std Dev (%)')
        fig.update_xaxes(tickformat='%b %Y')
        show_chart(fig, width='stretch')
        log.info("Rolling Std tab: chart rendered")
    _frag_rstd()


# ══════════════════════════════════════════════
# TAB 6 — ROLLING SHARPE
# ══════════════════════════════════════════════
with tab_rsharpe:
    @st.fragment
    def _frag_rsharpe():
        """Re-runs on its own when a widget inside it changes, instead of the whole page."""
        log.info("TAB: Rolling Sharpe — rendering rolling Sharpe chart")
        md('<div class="section-title">Rolling Sharpe Ratio</div>', unsafe_allow_html=True)
        how_to('rsharpe')
        md(f'<div class="section-sub">((1 + avg monthly excess return) ^ 12 − 1) ÷ (std of monthly excess returns × √12) · Risk-free: {rf_desc} (÷ 12 per month)</div>',
                    unsafe_allow_html=True)

        sharpe_window = st.slider(
            "Rolling Window (months)", min_value=6, max_value=60, value=39, step=1, key='sharpe_window'
        )
        log.debug("Rolling Sharpe tab: window=%d months", sharpe_window)

        fig = go.Figure()
        for i, p in enumerate(portfolios):
            rs = A.rolling_metric(df[p], sharpe_window, 'sharpe', ann_factor, rf_const, rf_series)
            if rs.empty:
                log.warning("Rolling Sharpe tab: no data for '%s' with window=%d — trace skipped", p, sharpe_window)
                continue
            log.debug("Rolling Sharpe tab: '%s' → %d data-points", p, len(rs))
            fig.add_trace(go.Scatter(
                x=rs.index, y=rs.values,
                name=p,
                line=dict(color=PALETTE[i % len(PALETTE)], width=1.8),
                mode='lines',
                hovertemplate=f'<b>{p}</b><br>%{{x|%b %Y}}<br>Sharpe: %{{y:.2f}}<extra></extra>',
            ))

        if bench is not None:
            add_bench_trace(fig, A.rolling_metric(bench, sharpe_window, 'sharpe', ann_factor, rf_const, rf_series),
                            'Sharpe: %{y:.2f}')
        apply_layout(fig, yaxis_title='Sharpe Ratio')
        fig.update_xaxes(tickformat='%b %Y')
        # Dotted zero-line: Sharpe > 0 means the portfolio beat the risk-free rate
        fig.add_hline(y=0, line_dash='dot', line_color='rgba(255,255,255,0.1)', line_width=1)
        show_chart(fig, width='stretch')
        log.info("Rolling Sharpe tab: chart rendered")
    _frag_rsharpe()


# ══════════════════════════════════════════════
# TAB 7 — ROLLING CAGR
# ══════════════════════════════════════════════
with tab_rcagr:
    @st.fragment
    def _frag_rcagr():
        """Re-runs on its own when a widget inside it changes, instead of the whole page."""
        log.info("TAB: Rolling CAGR — detecting optimal window and rendering chart")
        md('<div class="section-title">Rolling CAGR</div>', unsafe_allow_html=True)
        how_to('rcagr')

        def _window_arrays(frame: pd.DataFrame) -> tuple[list, int]:
            """Rolling base (month-end, or quarter for quarterly data) values per portfolio."""
            arrs, mpo = [], 1
            for p in frame.columns:
                base, _, mpo = A.rolling_base(frame[p], ann_factor)
                arrs.append(base.values)
            return arrs, mpo

        def _median_cagr(nav_arr, w_months, mpo):
            """Median CAGR (%) over all windows of w_months, or NaN if history is too short."""
            w = max(2, int(round(w_months / mpo)))
            n = len(nav_arr)
            if n < w:
                return np.nan
            starts = nav_arr[:n - w + 1]
            ends = nav_arr[w - 1:]
            with np.errstate(divide='ignore', invalid='ignore'):
                cagrs = np.where(starts > 0, (ends / starts) ** (12 / w_months) - 1, np.nan) * 100
            return float(np.nanmedian(cagrs)) if np.any(~np.isnan(cagrs)) else np.nan

        @st.cache_data(show_spinner=False)
        def find_optimal_cagr_window(frame: pd.DataFrame, af: int) -> int:
            """
            Search windows 12–60 months and return the one with the highest
            average median rolling CAGR across the selected portfolios
            (over the dates chosen in Filters). Cached per selection.
            """
            arrs, mpo = _window_arrays(frame)
            best_window, best_score = 39, -np.inf
            for w in range(12, 61):
                scores = [m for m in (_median_cagr(a, w, mpo) for a in arrs) if not np.isnan(m)]
                if scores and np.mean(scores) > best_score:
                    best_score, best_window = float(np.mean(scores)), w
            log.info("find_optimal_cagr_window: optimal=%d months (score=%.2f%%)", best_window, best_score)
            return best_window

        optimal_window = find_optimal_cagr_window(df, ann_factor)
        log.info("Rolling CAGR tab: optimal window=%d months", optimal_window)
        md(f"""
            <div class="info-box">
            ℹ️ <b>Default window:</b> <b style="color:#00CFFF">{optimal_window} months</b> — 
            the lookback that happened to produce the highest median rolling CAGR for this dataset 
            (searched 12–60 months). This is not a forecast or a statistically "correct" window — 
            it reflects which period looked best in hindsight. Adjust the slider below to explore others.
            </div>
            """, unsafe_allow_html=True)


        cagr_window = st.slider(
            "Rolling Window (months)",
            min_value=12, max_value=60,
            value=optimal_window,
            step=1, key='cagr_window',
        )
        log.debug("Rolling CAGR tab: user-selected window=%d months", cagr_window)

        fig = go.Figure()
        for i, p in enumerate(portfolios):
            rs = A.rolling_metric(df[p], cagr_window, 'cagr', ann_factor)
            if rs.empty:
                log.warning("Rolling CAGR tab: no data for '%s' with window=%d — trace skipped", p, cagr_window)
                continue
            log.debug("Rolling CAGR tab: '%s' → %d data-points", p, len(rs))
            fig.add_trace(go.Scatter(
                x=rs.index, y=rs.values,
                name=p,
                line=dict(color=PALETTE[i % len(PALETTE)], width=1.8),
                mode='lines',
                hovertemplate=f'<b>{p}</b><br>%{{x|%b %Y}}<br>CAGR: %{{y:.2f}}%<extra></extra>',
            ))

        if bench is not None:
            add_bench_trace(fig, A.rolling_metric(bench, cagr_window, 'cagr', ann_factor), 'CAGR: %{y:.2f}%')
        apply_layout(fig, yaxis_title='Rolling CAGR (%)')
        fig.update_xaxes(tickformat='%b %Y')
        fig.add_hline(y=0, line_dash='dot', line_color='rgba(255,255,255,0.1)', line_width=1)
        show_chart(fig, width='stretch')

        # ── Median Rolling CAGR Heatmap Table ────────────────────────────
        md("**Median Rolling CAGR by Window (12–60 months)**")
        log.debug("Rolling CAGR tab: building median CAGR heatmap table")
        heat_data = {}
        heat_arrs, heat_mpo = _window_arrays(df[portfolios])
        for w in range(12, 61):
            heat_data[w] = {p: (round(v, 2) if not np.isnan(v) else np.nan)
                            for p, v in ((p, _median_cagr(a, w, heat_mpo)) for p, a in zip(portfolios, heat_arrs))}

        heat_df = pd.DataFrame(heat_data).T.astype(float)
        heat_df.index.name = 'Window (months)'
        log.info("Rolling CAGR tab: heatmap table shape=%s", heat_df.shape)

        def color_column(col):
            """
            Per-column light-green gradient colouring for the heatmap.
            Higher median CAGR in a column gets a slightly deeper green;
            the lowest value gets the palest shade.  Font is always black
            so it remains legible against the green background.
            """
            mn, mx = col.min(), col.max()
            rng = mx - mn if mx != mn else 1
            styles = []
            for v in col:
                if pd.isna(v):
                    styles.append('color: #6B85A8; text-align: center;')
                else:
                    intensity = (v - mn) / rng   # 0 = lowest value, 1 = highest value
                    g = int(225 + intensity * 15)
                    r = int(225 - intensity * 60)
                    b = int(220 - intensity * 60)
                    styles.append(
                        f'background-color: rgb({r},{g},{b}); '
                        f'color: #000000; text-align: center; font-family: Space Mono; font-weight: 500;'
                    )
            return styles

        styled_heat = text_table(heat_df, lambda x: f"{x:+.2f}%", color_column, axis=0)
        show_table(styled_heat, width='stretch', height=420)
        log.info("Rolling CAGR tab: complete")
    _frag_rcagr()


# ══════════════════════════════════════════════
# TAB — ROBUSTNESS ANALYSIS (win:loss scenario bootstrap)
# ══════════════════════════════════════════════
SCENARIO_VERSION = 3   # bump when the scenario method changes, so old cached results are not reused


@st.cache_data(show_spinner=False)
def run_scenarios(fund_nav: pd.Series, bench_nav: pd.Series, af: int, version: int = SCENARIO_VERSION) -> dict:
    """Cached so the 1,000 simulations run once per portfolio / filter choice."""
    return A.scenario_analysis(fund_nav, bench_nav, af, n_sims=1000, seed=42)


BOX_STEPS = [round(x / 10, 1) for x in range(11)]     # 0.0, 0.1 … 1.0 for the box plot


def _hex_rgba(color: str, alpha: float) -> str:
    return f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:7], 16)},{alpha})"


def scenario_box_chart(series_stats: list, title: str, y_title: str):
    """
    One box plot with the portfolio and benchmark side by side for each win probability.
    series_stats = [(name, color, {w: box_stats}), …] — numbers are pre-computed.
    """
    fig = go.Figure()
    for name, color, stats in series_stats:
        ws = [w for w in BOX_STEPS if w in stats]
        labels = [f"{w:.2f}" for w in ws]
        fig.add_trace(go.Box(
            x=labels, name=name, offsetgroup=name, legendgroup=name,
            q1=[stats[w]['q1'] for w in ws], median=[stats[w]['median'] for w in ws],
            q3=[stats[w]['q3'] for w in ws], lowerfence=[stats[w]['lower'] for w in ws],
            upperfence=[stats[w]['upper'] for w in ws], mean=[stats[w]['mean'] for w in ws],
            boxmean=True, marker_color=color, line=dict(color=color, width=1.6),
            fillcolor=_hex_rgba(color, 0.15),
        ))
        ox, oy = [], []
        for w, lab in zip(ws, labels):
            ox += [lab] * len(stats[w]['outliers'])
            oy += list(stats[w]['outliers'])
        if oy:
            fig.add_trace(go.Scatter(
                x=ox, y=oy, mode='markers', name=name, offsetgroup=name, legendgroup=name,
                showlegend=False, marker=dict(color=color, size=4, opacity=0.6, symbol='circle-open'),
                hovertemplate=f'{name} outlier: %{{y:.2%}}<extra></extra>',
            ))
    apply_layout(fig, yaxis_title=y_title, xaxis_title='Win Probability')
    fig.update_layout(title=dict(text=title, x=0.5, font=dict(family='Syne', size=15, color='#FFFFFF')),
                      boxmode='group', scattermode='group', yaxis_tickformat='.2%',
                      hovermode='closest', height=520, margin=dict(l=60, r=30, t=60, b=100),
                      legend=dict(orientation='h', y=-0.2, x=0.5, xanchor='center', yanchor='top'))
    fig.update_xaxes(type='category')
    return fig


def scenario_line_chart(series_means: list, actual: float, title: str, y_title: str):
    """
    Average return for each win probability (5% steps), portfolio vs benchmark,
    with the actual win probability marked.
    series_means = [(name, color, {w: mean}), …]
    """
    fig = go.Figure()
    for name, color, means in series_means:
        ws = sorted(means)
        fig.add_trace(go.Scatter(
            x=[w * 100 for w in ws], y=[means[w] for w in ws], name=name, mode='lines+markers',
            line=dict(color=color, width=2), marker=dict(size=6),
            hovertemplate=f'<b>{name}</b><br>Win probability: %{{x:.2f}}%<br>Average: %{{y:.2%}}<extra></extra>',
        ))
    fig.add_vline(x=actual * 100, line_dash='dot', line_color='rgba(255,255,255,0.45)', line_width=1.2,
                  annotation_text=f"Actual {actual:.2%}", annotation_position='top',
                  annotation_font=dict(color='#E8EFF8', size=11, family='Space Mono'))
    apply_layout(fig, yaxis_title=y_title, xaxis_title='Win Probability')
    fig.update_layout(title=dict(text=title, x=0.5, font=dict(family='Syne', size=15, color='#FFFFFF')),
                      yaxis_tickformat='.2%', hovermode='x unified', height=460,
                      margin=dict(l=60, r=30, t=70, b=100),
                      legend=dict(orientation='h', y=-0.22, x=0.5, xanchor='center', yanchor='top'))
    fig.update_xaxes(ticksuffix='%', tickformat='.2f', dtick=10, range=[-2, 102])
    return fig


with tab_robust:
    @st.fragment
    def _frag_robust():
        """Re-runs on its own when a widget inside it changes, instead of the whole page."""
        log.info("TAB: Robustness Analysis — scenario bootstrap")
        md('<div class="section-title">Robustness Analysis — Win:Loss Scenarios</div>', unsafe_allow_html=True)
        how_to('robust')
        md(
            '<div class="section-sub">12-month holding periods starting at every month-end (12-month return = 1-year CAGR). '
            'Win = benchmark 12-month return above 0. For each win probability, windows are drawn with replacement '
            'from the win and loss windows, 1,000 times; fund and benchmark returns from the same window stay together.</div>',
            unsafe_allow_html=True,
        )

        if bench is None:
            st.info("👆 Pick a **Benchmark** in Filters to run the robustness analysis.")
        else:
            rb_fund = st.selectbox("Portfolio", portfolios, key='robust_port',
                                   help="The analysis runs for one portfolio at a time against the benchmark.")
            with st.spinner("Running 1,000 simulations for each scenario…"):
                sc = run_scenarios(df[rb_fund], bench, ann_factor, SCENARIO_VERSION)

            if sc['n'] < 6 or not sc['fund']:
                st.warning("Not enough overlapping data between this portfolio and the benchmark "
                           "(need at least 6 twelve-month windows, i.e. about 1.50 years of data).")
            else:
                unit = sc['period']
                md(
                    f'<div class="info-box">📅 {sc["start"].strftime("%b %Y")} → {sc["end"].strftime("%b %Y")} · '
                    f'{sc["n"]} twelve-month windows (window end dates) · {sc["n_win"]} win / {sc["n_loss"]} loss '
                    f'windows for {bench_name} · <b>Actual win probability: {sc["actual_win"]:.2%}</b></div>',
                    unsafe_allow_html=True,
                )
                if sc['skipped']:
                    st.warning("Some scenarios were skipped because there were no "
                               f"{'loss' if sc['n_loss'] == 0 else 'win'} windows to draw from: "
                               + ', '.join(f"{w:.2f}" for w in sc['skipped']))

                p_color = PALETTE[portfolios.index(rb_fund) % len(PALETTE)]
                act_key = sc.get('actual_key', round(sc['actual_win'], 4))

                # ── Line chart: average return by win probability (5% steps + actual) ──
                f_means = {w: float(np.mean(v)) for w, v in sc['fund'].items()}
                b_means = {w: float(np.mean(v)) for w, v in sc['bench'].items()}
                show_chart(scenario_line_chart(
                    [(rb_fund, p_color, f_means), (f"{bench_name} (Benchmark)", BENCH_COLOR, b_means)],
                    sc['actual_win'], f"Average 12-Month Return (1-Year CAGR) by Win Probability — {rb_fund} vs {bench_name}",
                    "Average 12-Month Return"), width='stretch')
                if act_key in f_means:
                    st.caption(f"At the actual win probability ({sc['actual_win']:.2%}): {rb_fund} averages "
                               f"{f_means[act_key]:+.2%} and {bench_name} {b_means[act_key]:+.2%} over 12 months.")

                # ── Box plot: portfolio and benchmark side by side (10% steps) ──
                f_stats = {w: A.box_stats(sc['fund'][w]) for w in BOX_STEPS if w in sc['fund']}
                b_stats = {w: A.box_stats(sc['bench'][w]) for w in BOX_STEPS if w in sc['bench']}
                show_chart(scenario_box_chart(
                    [(rb_fund, p_color, f_stats), (f"{bench_name} (Benchmark)", BENCH_COLOR, b_stats)],
                    f"Scenario Analysis of {rb_fund} vs {bench_name}", "12-Month Returns"), width='stretch')

                md("**Average and median 12-month return by win probability**")
                summ = pd.DataFrame({
                    f'{rb_fund} — Mean': {f"{w:.2f}": s['mean'] for w, s in f_stats.items()},
                    f'{rb_fund} — Median': {f"{w:.2f}": s['median'] for w, s in f_stats.items()},
                    f'{bench_name} — Mean': {f"{w:.2f}": s['mean'] for w, s in b_stats.items()},
                    f'{bench_name} — Median': {f"{w:.2f}": s['median'] for w, s in b_stats.items()},
                })
                summ.index.name = 'Win Probability'
                show_table(text_table(summ, lambda x: f"{x:+.2%}"), width='stretch')
                st.caption("Box = middle 50% of simulated 12-month returns · line = median · dashed line = mean · "
                           "whiskers = furthest value within 1.50× the box height · circles = outliers. "
                           "Results use a fixed random seed, so they don't change between reruns.")
        log.info("Robustness Analysis tab: complete")
    _frag_robust()


# ══════════════════════════════════════════════
# TAB — VaR & CVaR (historical + Monte Carlo block bootstrap)
# ══════════════════════════════════════════════
def fmt_inr(v: float) -> str:
    """Rupees in Indian style: ₹12.3 lakh / ₹1.25 crore."""
    a = abs(v)
    if a >= 1e7:
        return f"₹{a / 1e7:,.2f} crore"
    if a >= 1e5:
        return f"₹{a / 1e5:,.2f} lakh"
    return f"₹{a:,.2f}"


with tab_risk:
    @st.fragment
    def _frag_risk():
        """Re-runs on its own when a widget inside it changes, instead of the whole page."""
        log.info("TAB: VaR & CVaR (Monte Carlo)")
        md('<div class="section-title">Value at Risk (VaR) &amp; Conditional VaR (CVaR)</div>',
                    unsafe_allow_html=True)
        how_to('risk')
        md(
            '<div class="section-sub">Monte Carlo: 10,000 possible paths built from blocks of real consecutive months '
            '(stationary block bootstrap) · −8% = an 8% loss</div>',
            unsafe_allow_html=True,
        )

        h_opts = [h for h in A.HORIZON_MONTHS if ann_factor != 4 or h % 3 == 0]
        rc1, rc2, rc3 = st.columns([2.2, 1.2, 1.8])
        with rc1:
            rk_h = st.radio("Holding period", h_opts, index=len(h_opts) - 1, key='risk_h', horizontal=True,
                            format_func=lambda h: f"{h} month{'s' if h > 1 else ''}")
        with rc2:
            var_conf_lbl = st.radio("Confidence", ['95%', '99%'], key='var_conf', horizontal=True,
                                    help="95% = the worst 1 in 20 outcomes; 99% = the worst 1 in 100.")
        with rc3:
            block_choice = st.selectbox(
                "Block length", ['Auto (per portfolio)', '1 month', '3 months', '6 months', '12 months'],
                key='mc_block',
                help="Average length of the runs of consecutive real months used to build each path. "
                     "Auto picks it from each portfolio's own data, so it can differ between portfolios.",
            )
        if st.session_state.get('_var_conf_seen', var_conf_lbl) != var_conf_lbl:
            st.session_state['_var_conf_seen'] = var_conf_lbl
            st.rerun(scope='app')          # Distribution tab and factsheets also use this confidence
        st.session_state['_var_conf_seen'] = var_conf_lbl
        var_conf = 0.95 if var_conf_lbl == '95%' else 0.99
        tail_txt = "1 in 20" if var_conf == 0.95 else "1 in 100"
        block_arg = 'auto' if block_choice.startswith('Auto') else int(block_choice.split()[0])

        risk_items = [(p, df[p], PALETTE[i % len(PALETTE)]) for i, p in enumerate(portfolios)]
        if bench is not None:
            risk_items.append((f"{bench_name} (Benchmark)", bench, BENCH_COLOR))
        with st.spinner("Running 10,000 Monte Carlo paths per portfolio…"):
            risk = {name: risk_numbers(s, ann_factor, var_conf, block_arg) for name, s, _ in risk_items}
        colors = {name: c for name, _, c in risk_items}
        ok_names = [n for n in risk if rk_h in risk[n]['res']]
        short = [n for n in risk if n not in ok_names]

        if not ok_names:
            st.warning("Not enough history for Monte Carlo VaR — each portfolio needs at least 24 monthly returns.")
        else:
            # ── 1. Risk ladder: VaR and CVaR side by side, safest at the top ──
            md(f'<div class="section-title" style="font-size:15px">How bad can a bad {rk_h}-month period get?'
                        f'</div>', unsafe_allow_html=True)
            order = sorted(ok_names, key=lambda n: risk[n]['res'][rk_h]['cvar'], reverse=True)
            fig = go.Figure()
            fig.add_trace(go.Bar(
                y=order, x=[risk[n]['res'][rk_h]['cvar'] for n in order], orientation='h',
                name=f'CVaR — average of the worst {tail_txt}',
                marker=dict(color=[colors[n] for n in order], opacity=0.35),
                text=[f"CVaR {risk[n]['res'][rk_h]['cvar']:+.2%}" for n in order], textposition='outside',
                textfont=dict(color='#C8D8EA', size=11, family='Space Mono'),
                hovertemplate='<b>%{y}</b><br>CVaR: %{x:.2%}<extra></extra>',
            ))
            fig.add_trace(go.Bar(
                y=order, x=[risk[n]['res'][rk_h]['var'] for n in order], orientation='h',
                name=f'VaR — {tail_txt} outcomes are worse than this',
                marker=dict(color=[colors[n] for n in order]),
                text=[f"VaR {risk[n]['res'][rk_h]['var']:+.2%}" for n in order], textposition='inside',
                insidetextanchor='end', textfont=dict(color='#04080F', size=11, family='Space Mono'),
                hovertemplate='<b>%{y}</b><br>VaR: %{x:.2%}<extra></extra>',
            ))
            apply_layout(fig, xaxis_title=f'{rk_h}-month return at {var_conf_lbl} confidence')
            fig.update_layout(barmode='overlay', bargap=0.35, height=max(240, 70 * len(order) + 90),
                              xaxis_tickformat='.2%', hovermode='closest', showlegend=False,
                              margin=dict(l=10, r=60, t=20, b=60))
            fig.update_yaxes(autorange='reversed')          # safest (smallest loss) at the top
            fig.add_vline(x=0, line_color='rgba(255,255,255,0.3)', line_width=1)
            show_chart(fig, width='stretch')
            st.caption(f"Top = smallest losses in bad times. **Solid bar = VaR** ({tail_txt} outcomes are worse), "
                       f"**faded bar = CVaR** (average of those worst outcomes). "
                       f"Bars to the right of 0 mean even the worst {tail_txt} simulated periods did not lose money.")

            # ── 2. In rupees ──────────────────────────────────────────────
            md('<div class="section-title" style="font-size:15px">What it means in rupees</div>',
                        unsafe_allow_html=True)
            amt = st.number_input("Amount invested (₹)", min_value=10_000, value=1_00_00_000, step=10_00_000,
                                  key='risk_amt', format="%d",
                                  help="Type any amount — e.g. 10000000 for ₹1 crore.")
            inr_rows = []
            for n in order:
                r = risk[n]['res'][rk_h]
                v_amt, c_amt = r['var'] * amt, r['cvar'] * amt
                inr_rows.append({
                    'Portfolio': n,
                    f'Chance of a loss over {rk_h}M': f"{r['p_loss']:.2%}",
                    f'{tail_txt} chance of losing more than': (fmt_inr(v_amt) if v_amt < 0 else f"no loss (gain {fmt_inr(v_amt)})"),
                    'Average loss in those bad cases': (fmt_inr(c_amt) if c_amt < 0 else f"no loss (gain {fmt_inr(c_amt)})"),
                    'Typical outcome (median)': f"{'+' if r['median'] >= 0 else '−'}{fmt_inr(r['median'] * amt)}",
                })
            show_table(pd.DataFrame(inr_rows).set_index('Portfolio'), width='stretch')
            st.caption(f"Based on {fmt_inr(amt)} invested at the start of a {rk_h}-month period, "
                       f"from 10,000 simulated paths per portfolio.")

            # ── 3. Simulated outcomes for one portfolio ───────────────────
            md("---")
            md('<div class="section-title" style="font-size:15px">All 10,000 simulated outcomes</div>',
                        unsafe_allow_html=True)
            rk_name = st.selectbox("Portfolio", ok_names, key='risk_port')
            r = risk[rk_name]['res'][rk_h]
            samp = np.asarray(risk[rk_name]['samples'][rk_h], dtype=float)
            col = colors[rk_name]
            lo, hi = np.percentile(samp, [0.2, 99.8])
            bins = np.linspace(lo, hi, 61)
            cnt, edges = np.histogram(np.clip(samp, lo, hi), bins=bins)
            mids = (edges[:-1] + edges[1:]) / 2
            in_tail = mids <= r['var']
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(x=mids, y=cnt / cnt.sum(), marker_color=[('#FF4E6A' if t else col) for t in in_tail],
                                  marker_line_width=0, opacity=0.85, showlegend=False,
                                  hovertemplate='Return ≈ %{x:.2%}<br>Share of paths: %{y:.2%}<extra></extra>'))
            for x, lbl, dash, c in ((r['var'], f"VaR {r['var']:+.2%}", 'dash', '#FFB84D'),
                                    (r['cvar'], f"CVaR {r['cvar']:+.2%}", 'dot', '#FF4E6A'),
                                    (r['median'], f"Median {r['median']:+.2%}", 'dot', '#C8D8EA')):
                fig2.add_vline(x=x, line_dash=dash, line_color=c, line_width=1.6,
                               annotation_text=lbl, annotation_position='top',
                               annotation_font=dict(color=c, size=11, family='Space Mono'))
            apply_layout(fig2, xaxis_title=f'Simulated {rk_h}-month return', yaxis_title='Share of the 10,000 paths')
            fig2.update_layout(xaxis_tickformat='.2%', yaxis_tickformat='.2%', height=400, bargap=0.02,
                               hovermode='closest', margin=dict(l=60, r=30, t=40, b=60))
            show_chart(fig2, width='stretch')
            st.caption(f"Red bars = the worst {tail_txt} outcomes (the VaR tail); CVaR is their average. "
                       f"{r['p_loss']:.2%} of simulated {rk_h}-month periods for {rk_name} ended with a loss.")

            # ── 4. Every holding period at a glance ───────────────────────
            md("---")
            md('<div class="section-title" style="font-size:15px">Every holding period at a glance</div>',
                        unsafe_allow_html=True)
            grid = {}
            for n in ok_names:
                row = {}
                for h in h_opts:
                    rr = risk[n]['res'].get(h, {})
                    row[f"VaR {h}M"] = rr.get('var', np.nan)
                for h in h_opts:
                    rr = risk[n]['res'].get(h, {})
                    row[f"CVaR {h}M"] = rr.get('cvar', np.nan)
                grid[n] = row
            grid_df = pd.DataFrame(grid).T
            grid_df.index.name = 'Portfolio'

            def _neg_shade(c):
                valid = c.dropna()
                low = valid.min() if len(valid) else 0
                return ['' if (pd.isna(v) or v >= 0 or low >= 0)
                        else f'background-color: rgba(255,78,106,{0.08 + 0.32 * (v / low):.2f});' for v in c]
            show_table(text_table(grid_df, lambda x: f"{x:+.2%}", _neg_shade, axis=0), width='stretch')
            blocks = {n: risk[n]['block'] for n in ok_names}
            st.caption("Deeper red = bigger loss within each column. Block length used: "
                       + " · ".join(f"{n}: {b:.2f} m" for n, b in blocks.items() if pd.notna(b)) + ".")

            # ── 5. Block-length check ─────────────────────────────────────
            with st.expander(f"Does the block length change the answer? — {rk_name}"):
                rk_series = {n: s for n, s, _ in risk_items}[rk_name]
                sens = {}
                for b in ['auto', 1, 3, 6, 12]:
                    mc_b = risk_numbers(rk_series, ann_factor, var_conf, b)
                    label = (f"Auto ({mc_b['block']:.2f} m)" if b == 'auto' and pd.notna(mc_b['block'])
                             else 'Auto' if b == 'auto' else f"{b} month{'s' if b > 1 else ''}")
                    sens[label] = {f"{m} {h}M": mc_b['res'].get(h, {}).get(m.lower(), np.nan)
                                   for h in (6, 12) if h in h_opts for m in ('VaR', 'CVaR')}
                sens_df = pd.DataFrame(sens).T
                sens_df.index.name = 'Block length'
                show_table(text_table(sens_df, lambda x: f"{x:+.2%}"), width='stretch')
                st.caption("If these rows are close, the block choice doesn't matter much. If longer blocks give clearly "
                           "worse numbers, bad months in this portfolio tend to come in runs — trust the longer blocks.")

        if short:
            st.caption(f"Not enough history for Monte Carlo VaR (needs 24 monthly returns): {', '.join(short)}.")
        log.info("VaR & CVaR tab: complete")
    _frag_risk()


# ══════════════════════════════════════════════
# TAB 8 — YEARLY RETURNS
# ══════════════════════════════════════════════
with tab_yearly:
    log.info("TAB: Yearly Returns — computing year-by-year returns")
    md('<div class="section-title">Year-wise Returns</div>', unsafe_allow_html=True)
    how_to('yearly')

    # ── Year-by-year return computation ──────────────────────────────
    # The first year is typically partial (start date → Dec of that year);
    # the raw start NAV is used as the denominator so the partial-year
    # return is measured from the actual first observation.
    yearly = {}
    yearly_cols = list(portfolios)
    yearly_src = {p: df[p] for p in portfolios}
    if bench is not None:
        bcol_y = f"{bench_name} (Benchmark)"
        yearly_cols.append(bcol_y)
        yearly_src[bcol_y] = bench
    for p in yearly_cols:
        nav = yearly_src[p].dropna()
        nav = nav[nav > 0]
        if nav.empty:
            yearly[p] = {}
            continue
        annual = nav.resample('YE').last()   # month-end last value per calendar year
        year_rets = {}

        for yi, dt in enumerate(annual.index):
            yr = dt.year
            end_nav = annual.iloc[yi]

            if yi == 0:
                # First year: denominator is the very first NAV in the series
                start_nav = nav.iloc[0]
            else:
                # Subsequent years: denominator is the end-of-previous-year NAV
                start_nav = annual.iloc[yi - 1]

            if start_nav > 0:
                year_rets[yr] = (end_nav / start_nav - 1) * 100
                log.debug("Yearly '%s' %d: start=%.2f end=%.2f ret=%.2f%%",
                          p, yr, start_nav, end_nav, year_rets[yr])
            else:
                log.warning("Yearly '%s' %d: non-positive start_nav=%.4f — year skipped", p, yr, start_nav)

        yearly[p] = year_rets

    all_years = sorted(set().union(*[set(r.keys()) for r in yearly.values()]))
    st.caption("The first and last years may be partial — they run from / to the dates set in Filters.")
    log.info("Yearly tab: years_covered=%s portfolios=%d", all_years, len(portfolios))

    # ── Bar chart ────────────────────────────────────────────────────
    fig = go.Figure()
    for i, p in enumerate(yearly_cols):
        ret = yearly[p]
        y_vals = [ret.get(yr, None) for yr in all_years]
        is_b = bench is not None and i == len(yearly_cols) - 1
        fig.add_trace(go.Bar(
            x=[str(y) for y in all_years],
            y=y_vals,
            name=p,
            marker_color=BENCH_COLOR if is_b else PALETTE[i % len(PALETTE)],
            marker_opacity=0.8,
            offsetgroup=str(i),
            hovertemplate=f'<b>{p}</b><br>Year: %{{x}}<br>Return: %{{y:.2f}}%<extra></extra>',
        ))

    apply_layout(fig, yaxis_title='Return (%)')
    fig.update_layout(barmode='group', bargap=0.2)
    # Reference line at zero: positive bars above, negative bars below
    fig.add_hline(y=0, line_dash='dot', line_color='rgba(255,255,255,0.15)', line_width=1)
    show_chart(fig, width='stretch')

    # ── Yearly returns styled table ───────────────────────────────────
    table_data = {p: {yr: yearly[p].get(yr, np.nan) for yr in all_years} for p in yearly_cols}
    yearly_df = pd.DataFrame(table_data, index=all_years).astype(float)
    yearly_df.index.name = 'Year'

    def color_row(row):
        """
        Per-row light-green gradient colouring for the yearly returns table.
        Within each year (row), the best-returning portfolio gets the deepest
        green; the worst gets the palest shade.  Black font for legibility.
        """
        valid = row.dropna()
        if valid.empty:
            return [''] * len(row)
        mn, mx = valid.min(), valid.max()
        rng = mx - mn if mx != mn else 1
        styles = []
        for v in row:
            if pd.isna(v):
                styles.append('color: #6B85A8; text-align: center;')
            else:
                intensity = (v - mn) / rng
                g = int(225 + intensity * 15)
                r = int(225 - intensity * 60)
                b = int(220 - intensity * 60)
                styles.append(
                    f'background-color: rgb({r},{g},{b}); '
                    f'color: #000000; text-align: center; font-family: Space Mono; font-weight: 500;'
                )
        return styles

    yearly_df.index.name = 'Year'
    yearly_df.index = yearly_df.index.astype(str)
    styled_yearly = text_table(yearly_df, lambda x: f"{x:+.2f}%", color_row, axis=1)
    show_table(styled_yearly, width='stretch')
    st.caption("— = no data for that year (the portfolio had not started yet, or has no NAVs in that year).")
    log.info("Yearly Returns tab: complete")


# ══════════════════════════════════════════════
# TAB 9 — DISTRIBUTION (Monthly Returns KDE)
# ══════════════════════════════════════════════
with tab_dist:
    log.info("TAB: Distribution — computing monthly return KDE plots for %d portfolios", len(portfolios))
    dist_unit = 'Quarterly' if ann_factor == 4 else 'Monthly'
    md(f'<div class="section-title">{dist_unit} Returns Distribution</div>', unsafe_allow_html=True)
    how_to('dist')
    md(
        '<div class="section-sub">'
        'KDE on independent monthly returns · Dashed = fitted Normal · '
        'Each point = one calendar month · No overlapping windows'
        '</div>',
        unsafe_allow_html=True,
    )

    from scipy.stats import norm as sp_norm


    ncols = 2
    dist_items = [(p, df[p], PALETTE[i % len(PALETTE)]) for i, p in enumerate(portfolios)]
    if bench is not None:
        dist_items.append((f"{bench_name} (Benchmark)", bench, BENCH_COLOR))
    nrows = (len(dist_items) + ncols - 1) // ncols

    for row in range(nrows):
        cols_dist = st.columns(ncols)
        for col in range(ncols):
            idx = row * ncols + col
            if idx >= len(dist_items):
                break

            p, nav_s, color = dist_items[idx]
            ret = A.period_returns(nav_s, ann_factor)

            if len(ret) < 6:
                log.warning("Distribution tab '%s': only %d monthly obs — skipping KDE", p, len(ret))
                with cols_dist[col]:
                    st.warning(f"{p}: not enough {dist_unit.lower()} observations for a distribution (need 6+)")
                continue

            ret_arr = ret.values

            # ── KDE with Silverman's bandwidth rule ──────────────────
            # Silverman's rule is a good default for unimodal, roughly
            # normal data; it may under-smooth for heavy-tailed distributions
            kde = gaussian_kde(ret_arr, bw_method='silverman')
            x_min = ret_arr.mean() - 4 * ret_arr.std()
            x_max = ret_arr.mean() + 4 * ret_arr.std()
            xs = np.linspace(x_min, x_max, 300)
            ys = kde(xs)

            # Fitted normal density: same mean and std as the empirical returns
            # Overlay lets the user visually assess skewness and heavy tails
            normal_ys = sp_norm.pdf(xs, ret_arr.mean(), ret_arr.std())

            # ── Descriptive statistics ────────────────────────────────
            ret_s = pd.Series(ret_arr)
            monthly_mean = float(ret_s.mean())
            monthly_std  = float(ret_s.std())
            _ppy_d       = 4 if ann_factor == 4 else 12
            skew_m       = float(ret_s.skew())
            kurt_m       = float(ret_s.kurtosis())   # excess kurtosis (normal = 0)
            skew         = skew_m / np.sqrt(_ppy_d)  # scaled to a year, as in the Risk Return Profile
            kurt         = kurt_m / _ppy_d
            hit_rate     = float((ret_arr > 0).mean() * 100)   # % of positive months
            best_month   = float(ret_arr.max())
            worst_month  = float(ret_arr.min())
            n_months     = len(ret_arr)

            log.info(
                "Distribution tab '%s': n=%d mean=%.2f%% std=%.2f%% skew=%.2f kurt=%.2f hit=%.0f%%",
                p, n_months, monthly_mean, monthly_std, skew, kurt, hit_rate
            )

            # Full-period CAGR for context (not computed from returns here)
            m_full = all_metrics.get(p, {})
            cagr_ref = m_full.get('cagr', np.nan) * 100 if m_full else np.nan
            cagr_str = f"{cagr_ref:+.2f}%" if not np.isnan(cagr_ref) else "—"

            # ── Plotly figure ─────────────────────────────────────────
            fig = go.Figure()

            # Negative-return fill region (red tint)
            mask_neg = xs <= 0
            if mask_neg.any():
                fig.add_trace(go.Scatter(
                    x=xs[mask_neg], y=ys[mask_neg],
                    fill='tozeroy', fillcolor='rgba(255,78,106,0.15)',
                    line=dict(color='rgba(0,0,0,0)', width=0),
                    showlegend=False, hoverinfo='skip',
                ))

            # Positive-return fill region (portfolio colour tint)
            mask_pos = xs >= 0
            if mask_pos.any():
                rc, gc, bc = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
                fig.add_trace(go.Scatter(
                    x=xs[mask_pos], y=ys[mask_pos],
                    fill='tozeroy', fillcolor=f'rgba({rc},{gc},{bc},0.12)',
                    line=dict(color='rgba(0,0,0,0)', width=0),
                    showlegend=False, hoverinfo='skip',
                ))

            # KDE curve
            fig.add_trace(go.Scatter(
                x=xs, y=ys,
                name='KDE',
                line=dict(color=color, width=2.2),
                hovertemplate=f'{dist_unit} Return: %{{x:.2f}}%<br>Density: %{{y:.2f}}<extra></extra>',
            ))

            # Fitted normal overlay — dashed, muted colour
            fig.add_trace(go.Scatter(
                x=xs, y=normal_ys,
                name='Normal',
                line=dict(color='rgba(107,133,168,0.5)', width=1.2, dash='dash'),
                hoverinfo='skip',
            ))

            # Dashed mean line with annotation
            fig.add_vline(
                x=monthly_mean, line_dash='dash', line_color=color, line_width=1.2,
                annotation_text=f"Mean {monthly_mean:+.2f}%",
                annotation_font=dict(color=color, size=9, family='Space Mono'),
                annotation_position='top right',
            )

            # Dotted zero-return reference line
            fig.add_vline(x=0, line_dash='dot', line_color='rgba(255,255,255,0.15)', line_width=1)

            # Historical VaR / CVaR of the plotted returns (confidence from the Performance tab)
            d_conf = 0.99 if st.session_state.get('var_conf') == '99%' else 0.95
            d_var = d_cvar = np.nan
            if n_months >= A.MIN_VAR_OBS:
                d_var = float(np.percentile(ret_arr, (1 - d_conf) * 100))
                d_cvar = float(ret_arr[ret_arr <= d_var].mean())
                fig.add_vline(x=d_var, line_dash='dot', line_color='#FFB84D', line_width=1.4,
                              annotation_text=f"VaR {d_conf:.0%} {d_var:+.2f}%", annotation_position='top left',
                              annotation_font=dict(color='#FFB84D', size=9, family='Space Mono'))
                fig.add_vline(x=d_cvar, line_dash='dashdot', line_color='#FF4E6A', line_width=1.4,
                              annotation_text=f"CVaR {d_cvar:+.2f}%", annotation_position='bottom left',
                              annotation_font=dict(color='#FF4E6A', size=9, family='Space Mono'))

            apply_layout(fig, yaxis_title='Density')
            fig.update_layout(
                height=300,
                margin=dict(l=40, r=20, t=50, b=40),
                legend=dict(orientation='h', y=1.14, x=1, xanchor='right', font=dict(size=10)),
                title=dict(
                    text=(
                        f'<b style="color:{color}">{p}</b>  '
                        f'<span style="font-size:11px;color:#8BAAC8">'
                        f'n={n_months}{"q" if ann_factor == 4 else "mo"} · Mean {monthly_mean:+.2f}% · Std {monthly_std:.2f}% · '
                        f'Skew {skew:.2f} ({skew_m:.2f}) · Kurt {kurt:.2f} ({kurt_m:.2f}) · Hit {hit_rate:.2f}%'
                        + (f' · VaR {d_var:+.2f}% · CVaR {d_cvar:+.2f}%' if not np.isnan(d_var) else '')
                        + '</span>'
                    ),
                    font=dict(family='Syne', size=13, color='#FFFFFF'), x=0,
                ),
            )
            fig.update_xaxes(ticksuffix='%', tickformat='.2f', title_text=f'{dist_unit} Return (%)')

            with cols_dist[col]:
                show_chart(fig, width='stretch')
                log.debug("Distribution tab '%s': KDE chart rendered", p)

    log.info("Distribution tab: all charts rendered — session render complete")