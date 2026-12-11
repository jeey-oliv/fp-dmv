"""Modul bersama TUMOLYTICS: palet, CSS, header, dan pemuat data/model."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
FIG = ART / "figures"
if str(ART) not in sys.path:
    sys.path.insert(0, str(ART))

APP_NAME = "TUMOLYTICS"
APP_FULL = "Tumor Data Intelligence"
APP_TAG = "Transforming Data into Understanding"
DISCLAIMER = ("Dashboard ini adalah proyek akademik berbasis data publik. Hasilnya bukan diagnosis dan tidak "
              "menggantikan pemeriksaan oleh tenaga medis.")

MODES = ["Statistik", "Dokter", "Edukasi"]
MODE_META = {
    "Dokter": {"emoji": "🩺", "label": "Mode Dokter", "desc": "Periksa satu kasus atau banyak kasus sekaligus, lengkap dengan alasan dan posisi kasus di data referensi."},
    "Edukasi": {"emoji": "🎀", "label": "Mode Edukasi", "desc": "Kenali tumor dan kanker payudara lewat kartu, kuis, dan eksplorasi sel yang interaktif."},
    "Statistik": {"emoji": "📊", "label": "Mode Statistik", "desc": "Dapur analisis: data, uji statistik, seleksi fitur, perbandingan model, kalibrasi, dan clustering."},
}

PALETTES = {
    "Dokter": dict(font="Inter", bg="#FFFFFF", bg2="#F5F9FE", accent="#7BA7D9", accent_soft="#E4EFFB", accent_dark="#2F5D8F",
                   head="#1F3A5A", text="#26364A", muted="#6C7D91", border="#E2EBF5", shadow="rgba(95,140,200,.12)",
                   cls_b="#7DB2E8", cls_m="#EE8FA8", seq=["#7DB2E8", "#EE8FA8", "#A9CCF2", "#F6B9C8", "#5F8FC7", "#D96C8C"]),
    "Statistik": dict(font="Inter", bg="#FFFFFF", bg2="#F6F9FD", accent="#8FB4E3", accent_soft="#E8F0FB", accent_dark="#355F93",
                      head="#22395A", text="#27374B", muted="#6C7D91", border="#E3EBF6", shadow="rgba(110,150,205,.12)",
                      pink="#F4B8C8", pink_soft="#FCEAF0", cls_b="#7DB2E8", cls_m="#EE8FA8",
                      seq=["#7DB2E8", "#EE8FA8", "#A9CCF2", "#F6B9C8", "#5F8FC7", "#D96C8C", "#B7A6E0", "#8FD1C0"]),
    "Edukasi": dict(font="Nunito", bg="#FFF9F3", bg2="#FFEFE2", accent="#FF9F8C", accent_soft="#FFE3D6", accent_dark="#C8564A",
                    yellow="#FFE7A0", yellow_soft="#FFF6D6", head="#8A3F36", text="#5B3F38", muted="#9B7A70", border="#FFD9C7",
                    shadow="rgba(255,150,120,.18)", cls_b="#7FC8B2", cls_m="#F2877C",
                    seq=["#7FC8B2", "#F2877C", "#FFD27A", "#FFB5A7", "#B7A6E0"]),
}
ZONE_COLOR = {"hijau": "#6CC4A1", "kuning": "#F5C469", "merah": "#E8878A"}
ZONE_SOFT = {"hijau": "#E6F6EF", "kuning": "#FFF4DA", "merah": "#FCE7E8"}
ZONE_ICON = {"hijau": "🟢", "kuning": "🟡", "merah": "🔴"}

LOGO_SVG = """
<svg viewBox="0 0 64 64" width="46" height="46" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <circle cx="32" cy="32" r="29" fill="%BG%" stroke="%RING%" stroke-width="3"/>
  <circle cx="32" cy="32" r="19" fill="none" stroke="%RING%" stroke-width="1.6" stroke-dasharray="3 4"/>
  <circle cx="32" cy="32" r="11" fill="%CORE%"/>
  <path d="M32 24.5v15M24.5 32h15" stroke="#fff" stroke-width="3.6" stroke-linecap="round"/>
</svg>"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Nunito:wght@400;600;700;800&display=swap');
html, body, .stApp, [class*="css"] { font-family: %FONT%, 'Segoe UI', system-ui, sans-serif; }
.stApp { background: %BG%; color: %TEXT%; }
.block-container { padding-top: 1.1rem; max-width: 1280px; }
section[data-testid="stSidebar"] { background: %BG2%; border-right: 1px solid %BORDER%; }
h1, h2, h3, h4 { color: %HEAD%; letter-spacing: -0.01em; }
p, li, label, .stMarkdown { color: %TEXT%; }
hr { border-color: %BORDER%; }

.tml-banner { position: relative; overflow: hidden; display: flex; align-items: center; justify-content: space-between;
  gap: 16px; padding: 14px 22px; margin-bottom: 14px; border-radius: 20px; border: 1px solid %BORDER%;
  background: linear-gradient(120deg, %BG% 0%, %BANNER2% 100%); box-shadow: 0 4px 18px %SHADOW%; }
.tml-brand { display: flex; align-items: center; gap: 14px; z-index: 2; }
.tml-name { font-weight: 800; font-size: 1.55rem; letter-spacing: .08em; color: %HEAD%; line-height: 1.05; }
.tml-tag { font-size: .8rem; color: %MUTED%; margin-top: 2px; }
.tml-badge { z-index: 2; background: %ACCENT_SOFT%; color: %ACCENT_DARK%; padding: 7px 16px; border-radius: 999px;
  font-weight: 700; font-size: .9rem; border: 1px solid %BORDER%; white-space: nowrap; }
.tml-ecg { position: absolute; left: 0; right: 0; bottom: 6px; width: 100%; height: 46px; opacity: .55; z-index: 1; }

.tml-card { background: #fff; border: 1px solid %BORDER%; border-radius: 18px; padding: 16px 20px; margin-bottom: 12px;
  box-shadow: 0 2px 12px %SHADOW%; }
.tml-card h4 { margin: 0 0 6px 0; }
.tml-soft { background: %ACCENT_SOFT%; border: 1px solid %BORDER%; border-radius: 16px; padding: 12px 16px; margin-bottom: 10px; }
.tml-kpi { background: #fff; border: 1px solid %BORDER%; border-radius: 16px; padding: 12px 16px; box-shadow: 0 2px 10px %SHADOW%; height: 100%; }
.tml-kpi .v { font-size: 1.6rem; font-weight: 800; color: %HEAD%; line-height: 1.15; }
.tml-kpi .l { font-size: .78rem; text-transform: uppercase; letter-spacing: .05em; color: %MUTED%; }
.tml-kpi .s { font-size: .8rem; color: %MUTED%; margin-top: 2px; }
.tml-note { font-size: .82rem; color: %MUTED%; }
.tml-disclaimer { background: %BG2%; border-left: 4px solid %ACCENT%; padding: 10px 14px; border-radius: 10px;
  font-size: .82rem; color: %MUTED%; margin-top: 16px; }

.zone-card { border-radius: 22px; padding: 20px 24px; border: 2px solid; margin-bottom: 10px; }
.zone-card .zt { font-size: 1.5rem; font-weight: 800; }
.zone-card .zp { font-size: 1rem; margin-top: 4px; }

.stButton > button, .stDownloadButton > button { border-radius: 999px; border: 1px solid %BORDER%; font-weight: 600; }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] { background: %ACCENT%; border-color: %ACCENT%; color: #fff; }
.stButton > button[kind="primary"]:hover { filter: brightness(.96); }
[data-testid="stPills"] button, [data-testid="stSegmentedControl"] button { border-radius: 999px !important; }
[data-testid="stPills"] button[aria-checked="true"], [data-testid="stPills"] button[aria-pressed="true"],
[data-testid="stPills"] button[kind="pillsActive"] { background: %ACCENT% !important; color: #fff !important; border-color: %ACCENT% !important; }
div[data-testid="stExpander"] { border-radius: 14px; border-color: %BORDER%; }
div[data-testid="stMetric"] { background: #fff; border: 1px solid %BORDER%; border-radius: 14px; padding: 10px 14px; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
%EXTRA%
</style>
"""

EXTRA_CSS = {
    "Dokter": "",
    "Statistik": """
.tml-pinkcard { background: %PINK_SOFT%; border: 1px solid #F8D9E2; border-radius: 16px; padding: 12px 16px; margin-bottom: 10px; }
.tml-kpi { border-top: 4px solid %PINK%; }
""",
    "Edukasi": """
.stApp { background-image: radial-gradient(circle at 12% 8%, %YELLOW_SOFT% 0, transparent 28%), radial-gradient(circle at 92% 90%, %ACCENT_SOFT% 0, transparent 32%); }
.tml-card { border-radius: 26px; border: 2px solid %BORDER%; }
.edu-hero { background: linear-gradient(135deg, %ACCENT_SOFT% 0%, %YELLOW_SOFT% 100%); border-radius: 28px; padding: 22px 28px; border: 2px solid %BORDER%; margin-bottom: 16px; }
.edu-hero h2 { margin: 0 0 4px 0; }
.flipcard { border-radius: 26px; padding: 22px 20px; min-height: 190px; display: flex; flex-direction: column; justify-content: center; text-align: center; border: 2px solid %BORDER%; box-shadow: 0 6px 18px %SHADOW%; }
.flipcard .fe { font-size: 2.2rem; }
.flipcard .ft { font-weight: 800; font-size: 1.15rem; color: %HEAD%; margin-top: 4px; }
.flipcard .fb { font-size: .98rem; color: %TEXT%; }
.edu-step { background: #fff; border: 2px solid %BORDER%; border-radius: 24px; padding: 20px 24px; box-shadow: 0 6px 18px %SHADOW%; }
.edu-step .big { font-size: 2.6rem; }
.stButton > button[kind="primary"] { background: %ACCENT%; border-color: %ACCENT%; }
""",
}


def inject_css(mode: str) -> None:
    p = PALETTES[mode]
    css = CSS.replace("%EXTRA%", EXTRA_CSS[mode])
    mapping = {
        "FONT": p["font"], "BG": p["bg"], "BG2": p["bg2"], "TEXT": p["text"], "HEAD": p["head"], "MUTED": p["muted"],
        "BORDER": p["border"], "SHADOW": p["shadow"], "ACCENT": p["accent"], "ACCENT_SOFT": p["accent_soft"],
        "ACCENT_DARK": p["accent_dark"], "PINK": p.get("pink", p["accent"]), "PINK_SOFT": p.get("pink_soft", p["accent_soft"]),
        "YELLOW_SOFT": p.get("yellow_soft", p["accent_soft"]),
        "BANNER2": p.get("yellow_soft", p.get("pink_soft", p["accent_soft"])),
    }
    for k in sorted(mapping, key=len, reverse=True):
        css = css.replace(f"%{k}%", mapping[k])
    st.markdown(css, unsafe_allow_html=True)


def _ecg_path(width=1200, base=26, amp=22):
    pts = [f"M0,{base}"]
    x = 0
    while x < width:
        pts += [f"L{x+60},{base}", f"L{x+72},{base-amp*0.4:.0f}", f"L{x+82},{base+amp*0.3:.0f}", f"L{x+92},{base-amp:.0f}",
                f"L{x+104},{base+amp:.0f}", f"L{x+114},{base}", f"L{x+150},{base}", f"L{x+160},{base-amp*0.25:.0f}", f"L{x+172},{base}", f"L{x+230},{base}"]
        x += 230
    return " ".join(pts)


def logo_html(mode: str) -> str:
    p = PALETTES[mode]
    return (LOGO_SVG.replace("%BG%", p["bg"]).replace("%RING%", p["accent"]).replace("%CORE%", p.get("pink", p["accent"]) if mode != "Edukasi" else p["accent"]))


def header(mode: str, badge: str | None = None) -> None:
    p = PALETTES[mode]
    meta = MODE_META[mode]
    badge = badge or f'{meta["emoji"]} {meta["label"]}'
    ecg = (f'<svg class="tml-ecg" viewBox="0 0 1200 52" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">'
           f'<path d="{_ecg_path()}" fill="none" stroke="{p["accent"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>')
    st.markdown(
        f'<div class="tml-banner"><div class="tml-brand">{logo_html(mode)}<div><div class="tml-name">{APP_NAME}</div>'
        f'<div class="tml-tag">{APP_FULL} · {APP_TAG}</div></div></div>'
        f'<div class="tml-badge">{badge}</div>{ecg}</div>',
        unsafe_allow_html=True)


def disclaimer_box() -> None:
    st.markdown(f'<div class="tml-disclaimer">⚕️ {DISCLAIMER}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> str:
    s = f'<div class="s">{sub}</div>' if sub else ""
    return f'<div class="tml-kpi"><div class="l">{label}</div><div class="v">{value}</div>{s}</div>'


def card(title: str, body: str, icon: str = "") -> None:
    st.markdown(f'<div class="tml-card"><h4>{icon} {title}</h4>{body}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ data & model
@st.cache_resource(show_spinner="Memuat model dan data referensi...")
def get_artifacts():
    import inference_helpers as ih
    return ih.load_artifacts(str(ART))


def helpers():
    import inference_helpers as ih
    return ih


@st.cache_data(show_spinner=False)
def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(ART / name)


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return pd.read_csv(ART / "dataset_bersih.csv")


@st.cache_data(show_spinner=False)
def test_probs():
    A = get_artifacts()
    d = get_dataset()
    te = d[d["split"] == "uji"].reset_index(drop=True)
    p = A["model"].predict_proba(te[A["features"]])[:, 1]
    y = (te["diagnosis_kode"] == "M").astype(int).values
    return p, y, te


def fmt_pct(p: float) -> str:
    return helpers().fmt_pct(p)


def style_fig(fig, mode: str, height: int | None = None, legend_bottom: bool = False):
    p = PALETTES[mode]
    fig.update_layout(
        template="plotly_white", font=dict(family=f"{p['font']}, Segoe UI, sans-serif", color=p["text"], size=13),
        colorway=p["seq"], margin=dict(l=10, r=10, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        title=dict(font=dict(size=16, color=p["head"])), hoverlabel=dict(bgcolor="white", font_size=12),
    )
    if height:
        fig.update_layout(height=height)
    if legend_bottom:
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5))
    fig.update_xaxes(gridcolor="rgba(0,0,0,.06)", zerolinecolor="rgba(0,0,0,.1)")
    fig.update_yaxes(gridcolor="rgba(0,0,0,.06)", zerolinecolor="rgba(0,0,0,.1)")
    return fig


def class_colors(mode: str) -> dict:
    p = PALETTES[mode]
    return {"Jinak": p["cls_b"], "Ganas": p["cls_m"]}


def show_error_missing_artifacts(e: Exception) -> None:
    st.error("Model atau data referensi tidak dapat dimuat.")
    st.markdown(
        "Pastikan folder `artifacts/` berisi hasil notebook (zip dari Colab) dan **versi scikit-learn di `requirements.txt` "
        "sama** dengan yang dipakai saat melatih model (lihat `artifacts/config.json` → `versi`).")
    st.exception(e)
