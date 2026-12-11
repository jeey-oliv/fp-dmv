"""TUMOLYTICS — Tumor Data Intelligence · Transforming Data into Understanding."""
import streamlit as st

from modes import common as C

st.set_page_config(page_title="TUMOLYTICS", page_icon="🩺", layout="wide", initial_sidebar_state="expanded")

_QP = {"statistik": "Statistik", "dokter": "Dokter", "edukasi": "Edukasi"}
if "mode" not in st.session_state:
    st.session_state["mode"] = _QP.get(str(st.query_params.get("mode", "")).lower())


def _set_mode(m):
    st.session_state["mode"] = m


def _from_sidebar():
    st.session_state["mode"] = st.session_state["mode_pick"]


mode = st.session_state["mode"]

with st.sidebar:
    st.markdown(f"### {C.APP_NAME}")
    st.caption(f"{C.APP_FULL}\n\n_{C.APP_TAG}_")
    if mode:
        st.session_state["mode_pick"] = mode
        st.radio("Pilih mode", C.MODES, key="mode_pick", on_change=_from_sidebar,
                 format_func=lambda m: f"{C.MODE_META[m]['emoji']} {C.MODE_META[m]['label']}")
        st.button("🏠 Kembali ke beranda", on_click=_set_mode, args=(None,), width="stretch")
    st.divider()
    st.caption("Proyek akademik · Data Mining dan Visualisasi\n\nHasil bukan diagnosis dan tidak menggantikan pemeriksaan tenaga medis.")

if mode is None:
    C.inject_css("Dokter")
    C.header("Dokter", badge="Pilih mode")
    st.markdown("## Selamat datang 👋")
    st.markdown("Dashboard ini mengolah data pengukuran inti sel dari benjolan payudara (dataset Breast Cancer Wisconsin) menjadi "
                "**pemahaman**: untuk peneliti, dokter, dan masyarakat. Pilih salah satu mode:")
    cols = st.columns(3, gap="large")
    tint = {"Statistik": ("#F6F9FD", "#E3EBF6", "#8FB4E3"), "Dokter": ("#F5F9FE", "#E2EBF5", "#7BA7D9"), "Edukasi": ("#FFEFE2", "#FFD9C7", "#FF9F8C")}
    for col, m in zip(cols, C.MODES):
        bg, bd, ac = tint[m]
        meta = C.MODE_META[m]
        with col:
            st.markdown(f'<div class="tml-card" style="background:{bg};border:2px solid {bd};min-height:210px"><div style="font-size:2.4rem">{meta["emoji"]}</div>'
                        f'<h3 style="margin:.2rem 0">{meta["label"]}</h3><div style="color:#6C7D91">{meta["desc"]}</div></div>', unsafe_allow_html=True)
            st.button(f"Masuk {meta['label']}", key=f"enter_{m}", on_click=_set_mode, args=(m,), type="primary", width="stretch")
    C.disclaimer_box()
else:
    C.inject_css(mode)
    C.header(mode)
    if mode == "Statistik":
        from modes import statistik as view
    elif mode == "Dokter":
        from modes import dokter as view
    else:
        from modes import edukasi as view
    view.render()
