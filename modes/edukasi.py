"""Mode Edukasi: fun, interaktif, minim teks. Tanpa prediksi individual."""
from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from . import common as C

MODE = "Edukasi"
PAGES = ["🃏 Kenali Istilahnya", "🧭 Alur Pemeriksaan", "🎯 Mitos atau Fakta", "🔬 Jelajah Sel"]

CARDS = [
    ("🫧", "Apa itu tumor?", "Benjolan atau massa dari sel yang tumbuh tidak semestinya. Tumor bisa jinak, bisa ganas.", "#FFE3D6"),
    ("🌼", "Tumor jinak", "Bukan kanker. Tidak menyerang jaringan di sekitarnya dan tidak menyebar ke bagian tubuh lain.", "#FFF6D6"),
    ("🎀", "Tumor ganas", "Inilah yang disebut kanker. Bisa menyerang jaringan sekitar dan menyebar ke bagian tubuh lain.", "#FFD9DD"),
    ("🤔", "Semua benjolan = kanker?", "Tidak. Banyak benjolan payudara bersifat jinak, misalnya fibroadenoma atau perubahan fibrokistik.", "#FFF6D6"),
    ("👀", "Jinak berarti boleh diabaikan?", "Tidak selalu. Dokter tetap bisa memantau apakah benjolan membesar, berubah, atau menimbulkan gejala.", "#FFE3D6"),
    ("🩺", "Siapa yang memastikan?", "Dokter, lewat gabungan pemeriksaan fisik, pencitraan, dan pemeriksaan sampel sel.", "#FFD9DD"),
]

STEPS = [
    ("🔍", "Menemukan perubahan", ["Ada benjolan atau perubahan pada payudara?", "Tidak semua benjolan adalah kanker, tapi jangan ditunda: periksakan ke tenaga kesehatan."]),
    ("🩺", "Pemeriksaan fisik", ["Dokter memeriksa dan meraba payudara serta area sekitarnya.", "Ini adalah satu dari tiga pilar pemeriksaan benjolan."]),
    ("🖼️", "Pencitraan", ["Dokter dapat meminta pencitraan, misalnya mammografi, untuk melihat benjolan lebih jelas.", "Gambar membantu menentukan langkah berikutnya."]),
    ("💉", "Mengambil sampel sel", ["Jarum halus (FNA) atau biopsi mengambil sedikit sel dari benjolan.", "Dari sampel inilah ukuran dan bentuk inti sel diukur, seperti pada data proyek ini."]),
    ("🔬", "Membaca hasil", ["Ahli patologi membaca sampel: jinak, meragukan, atau ganas.", "Hasil yang meragukan biasanya butuh pemeriksaan lanjutan."]),
    ("🗣️", "Rencana bersama dokter", ["Dokter menjelaskan hasil dan menentukan langkah: dipantau atau ditangani.", "Tanyakan apa pun yang belum jelas. Kamu berhak paham."]),
]

QUIZ = [
    ("Semua benjolan payudara pasti kanker.", False, "Banyak benjolan payudara jinak, misalnya fibroadenoma. Tetap periksakan ke dokter."),
    ("Tumor jinak tidak menyebar ke bagian tubuh lain.", True, "Tumor jinak tidak menginvasi jaringan sekitar dan tidak menyebar."),
    ("Kanker payudara hanya bisa terjadi pada perempuan.", False, "Laki-laki juga bisa terkena, meski jarang: kurang dari 1% dari semua kasus."),
    ("Tumor ganas sama artinya dengan kanker.", True, "Tumor ganas (malignant) adalah kanker."),
    ("Tumor jinak selalu boleh diabaikan.", False, "Dokter dapat memantau tumor jinak; ada yang membesar atau menimbulkan gejala."),
    ("Satu tes saja sudah cukup untuk memastikan jenis benjolan.", False, "Biasanya digabung: pemeriksaan fisik, pencitraan, dan pemeriksaan sampel sel."),
    ("Hasil prediksi komputer sudah cukup sebagai diagnosis.", False, "Model hanya alat bantu. Diagnosis tetap dibuat dokter dari pemeriksaan lengkap."),
    ("Pada data penelitian ini, inti sel ganas cenderung lebih besar daripada inti sel jinak.", True, "Median ukuran inti sel ganas jauh lebih besar. Tapi ada tumpang tindih, jadi ukuran saja tidak cukup."),
]


def _hero():
    st.markdown('<div class="edu-hero"><h2>🎀 Kenali benjolan payudara tanpa panik</h2>'
                '<div>Jelajahi lewat kartu, langkah, kuis, dan sel. Singkat, jelas, dan tidak menakutkan.</div></div>', unsafe_allow_html=True)


def page_kartu():
    st.markdown("### 🃏 Kenali istilahnya")
    st.caption("Klik **Balik** untuk melihat jawabannya.")
    flips = st.session_state.setdefault("edu_flip", {})
    for row in range(0, len(CARDS), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            i = row + j
            emo, title, back, color = CARDS[i]
            with col:
                if flips.get(i):
                    st.markdown(f'<div class="flipcard" style="background:{color}"><div class="fb">{back}</div></div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="flipcard" style="background:{color}"><div class="fe">{emo}</div><div class="ft">{title}</div></div>', unsafe_allow_html=True)
                if st.button("🔄 Balik" if not flips.get(i) else "↩️ Kembali", key=f"flip_{i}", width="stretch"):
                    flips[i] = not flips.get(i)
                    st.rerun()
    if st.button("Reset semua kartu"):
        st.session_state["edu_flip"] = {}
        st.rerun()


def page_alur():
    st.markdown("### 🧭 Alur pemeriksaan benjolan")
    i = st.session_state.setdefault("edu_step", 0)
    chips = "".join(
        f'<span style="display:inline-block;margin:3px;padding:6px 12px;border-radius:999px;font-weight:700;'
        f'background:{"#FF9F8C" if k == i else "#FFE3D6"};color:{"#fff" if k == i else "#8A3F36"}">{s[0]} {k + 1}</span>' for k, s in enumerate(STEPS))
    st.markdown(chips, unsafe_allow_html=True)
    st.progress((i + 1) / len(STEPS))
    emo, title, lines = STEPS[i]
    body = "".join(f"<p>{ln}</p>" for ln in lines)
    st.markdown(f'<div class="edu-step"><div class="big">{emo}</div><h3>Langkah {i + 1}: {title}</h3>{body}</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1, 3])
    if c1.button("◀ Sebelumnya", disabled=i == 0, width="stretch"):
        st.session_state["edu_step"] = i - 1
        st.rerun()
    if c2.button("Berikutnya ▶", disabled=i == len(STEPS) - 1, type="primary", width="stretch"):
        st.session_state["edu_step"] = i + 1
        st.rerun()
    st.caption("Urutan dan jenis pemeriksaan dapat berbeda pada tiap kasus. Dokter yang menentukan.")


def page_kuis():
    st.markdown("### 🎯 Mitos atau fakta?")
    s = st.session_state
    s.setdefault("quiz_i", 0)
    s.setdefault("quiz_score", 0)
    s.setdefault("quiz_answered", None)
    i = s["quiz_i"]
    if i >= len(QUIZ):
        sc = s["quiz_score"]
        msg = "Hebat! 🌟" if sc >= 6 else "Lumayan, coba lagi untuk skor lebih tinggi 💪"
        st.markdown(f'<div class="edu-step" style="text-align:center"><div class="big">🏆</div><h3>Skor kamu: {sc} / {len(QUIZ)}</h3><p>{msg}</p></div>', unsafe_allow_html=True)
        if sc >= 6 and not s.get("quiz_balloons"):
            st.balloons()
            s["quiz_balloons"] = True
        if st.button("Main lagi", type="primary"):
            for k in ["quiz_i", "quiz_score", "quiz_answered", "quiz_balloons"]:
                s.pop(k, None)
            st.rerun()
        return
    q, ans, why = QUIZ[i]
    st.progress(i / len(QUIZ), text=f"Pertanyaan {i + 1} dari {len(QUIZ)} · skor {s['quiz_score']}")
    st.markdown(f'<div class="edu-step"><h3>“{q}”</h3></div>', unsafe_allow_html=True)
    if s["quiz_answered"] is None:
        c1, c2 = st.columns(2)
        if c1.button("✅ Fakta", width="stretch", key=f"qf{i}"):
            s["quiz_answered"] = True
            s["quiz_score"] += int(ans is True)
            st.rerun()
        if c2.button("❌ Mitos", width="stretch", key=f"qm{i}"):
            s["quiz_answered"] = False
            s["quiz_score"] += int(ans is False)
            st.rerun()
    else:
        ok = s["quiz_answered"] == ans
        st.success(f"Benar! Ini **{'fakta' if ans else 'mitos'}**. {why}" if ok else f"Belum tepat. Ini sebenarnya **{'fakta' if ans else 'mitos'}**. {why}", icon="🎉" if ok else "💡")
        if st.button("Lanjut ▶", type="primary"):
            s["quiz_i"] += 1
            s["quiz_answered"] = None
            st.rerun()


def _cell_svg(radius, conc, rmin, rmax, cmin, cmax, rb, rm, size=320):
    cx = cy = size / 2
    sc = lambda r: 30 + (r - rmin) / (rmax - rmin) * 105
    irr = float(np.clip((conc - cmin) / (cmax - cmin), 0, 1))
    r0 = sc(radius)
    pts = []
    for a in range(0, 360, 3):
        th = math.radians(a)
        rr = r0 * (1 + irr * 0.20 * math.sin(11 * th) + irr * 0.07 * math.sin(3 * th + 1))
        pts.append(f"{cx + rr * math.cos(th):.1f},{cy + rr * math.sin(th):.1f}")
    dots = "".join(f'<circle cx="{cx + dx * r0:.1f}" cy="{cy + dy * r0:.1f}" r="{max(3, r0 * .07):.1f}" fill="#F2877C" opacity=".7"/>' for dx, dy in [(-.25, -.1), (.2, .15), (0, -.3)])
    return (f'<svg viewBox="0 0 {size} {size}" width="100%" style="max-width:340px" xmlns="http://www.w3.org/2000/svg">'
            f'<circle cx="{cx}" cy="{cy}" r="{size / 2 - 6}" fill="#FFF6D6" stroke="#FFD9C7" stroke-width="3"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{sc(rb):.1f}" fill="none" stroke="#7FC8B2" stroke-width="2" stroke-dasharray="6 5"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{sc(rm):.1f}" fill="none" stroke="#F2877C" stroke-width="2" stroke-dasharray="6 5"/>'
            f'<polygon points="{" ".join(pts)}" fill="#FFB5A7" fill-opacity=".85" stroke="#C8564A" stroke-width="3" stroke-linejoin="round"/>{dots}'
            f'<text x="{cx}" y="{size - 14}" text-anchor="middle" font-size="12" fill="#9B7A70">putus-putus hijau: median sel jinak · merah: median sel ganas</text></svg>')


def page_sel():
    st.markdown("### 🔬 Jelajah sel")
    st.caption("Geser slider dan lihat di mana nilai kamu berada dibanding sampel nyata di data penelitian. Ini bukan prediksi apa pun.")
    d = C.get_dataset()
    fr, fc = "radius_worst", "concave points_mean"
    rmin, rmax = float(d[fr].min()), float(d[fr].max())
    cmin, cmax = float(d[fc].min()), float(d[fc].max())
    rb, rm = float(d.loc[d["diagnosis"] == "Jinak", fr].median()), float(d.loc[d["diagnosis"] == "Ganas", fr].median())
    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        radius = st.slider("📏 Ukuran inti sel (radius)", rmin, rmax, float(d[fr].median()), 0.1)
        conc = st.slider("🌀 Ketidakteraturan tepi (titik cekung)", cmin, cmax, float(d[fc].median()), 0.001, format="%.3f")
        st.markdown(_cell_svg(radius, conc, rmin, rmax, cmin, cmax, rb, rm), unsafe_allow_html=True)
        st.caption("Ilustrasi sederhana, bukan citra asli.")
    with c2:
        cls = C.class_colors(MODE)
        for feat, val, ttl in [(fr, radius, "Ukuran inti sel"), (fc, conc, "Ketidakteraturan tepi")]:
            fig = go.Figure()
            for name in ["Jinak", "Ganas"]:
                fig.add_histogram(x=d.loc[d["diagnosis"] == name, feat], name=name, marker_color=cls[name], opacity=.7, histnorm="probability density", nbinsx=30)
            fig.add_vline(x=val, line_width=3, line_color="#8A3F36")
            fig.update_layout(barmode="overlay", title=ttl, xaxis_title="", yaxis_title="", yaxis_showticklabels=False)
            st.plotly_chart(C.style_fig(fig, MODE, height=240, legend_bottom=True), width="stretch")
            below_b = 100 * (d.loc[d["diagnosis"] == "Jinak", feat] <= val).mean()
            below_m = 100 * (d.loc[d["diagnosis"] == "Ganas", feat] <= val).mean()
            st.markdown(f'<div class="tml-soft">Di data: <b>{below_b:.0f}%</b> sampel jinak dan <b>{below_m:.0f}%</b> sampel ganas punya nilai sampai sekecil ini.</div>', unsafe_allow_html=True)
    st.markdown('<div class="tml-card"><h4>💡 Yang bisa dipetik</h4>Sel ganas cenderung lebih besar dan tepinya lebih tidak teratur, '
                'tetapi kedua kelompok <b>saling tumpang tindih</b>. Itulah mengapa satu angka tidak cukup dan dokter memakai beberapa pemeriksaan.</div>', unsafe_allow_html=True)


def render():
    _hero()
    page = st.pills("Menu", PAGES, default=PAGES[0], key="page_edukasi", label_visibility="collapsed") or PAGES[0]
    {PAGES[0]: page_kartu, PAGES[1]: page_alur, PAGES[2]: page_kuis, PAGES[3]: page_sel}[page]()
    with st.expander("Sumber dan catatan"):
        st.markdown(
            "- National Cancer Institute: [definisi tumor](https://www.cancer.gov/publications/dictionaries/cancer-terms/def/tumor) dan [apa itu kanker](https://www.cancer.gov/about-cancer/understanding/what-is-cancer)\n"
            "- MD Anderson: [tumor jinak vs ganas](https://www.mdanderson.org/cancerwise/2026/08/benign-vs--malignant-tumors--their-differences--explained.html)\n"
            "- Breastcancer.org: [kanker payudara pada pria](https://www.breastcancer.org/types/male-breast-cancer)\n"
            "- Data: Breast Cancer Wisconsin (Diagnostic), [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic)\n"
            "- Konten edukasi ini ringkasan umum, bukan nasihat medis. Untuk keluhan atau benjolan, temui tenaga kesehatan.")
    C.disclaimer_box()
