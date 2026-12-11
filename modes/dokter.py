"""Mode Dokter: ringkas, formal, interaktif."""
from __future__ import annotations

import html
from datetime import datetime
from io import StringIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import common as C

PAGES = ["🩺 Periksa Kasus", "🗺️ Peta Kasus", "📥 Unggah Banyak Kasus", "🕘 Riwayat", "📘 Cara Membaca & Batasan"]
MODE = "Dokter"

BASE_DESC = {
    "radius": "rata-rata jarak dari pusat inti sel ke tepinya (ukuran inti sel)",
    "texture": "variasi tingkat keabuan pada citra inti sel",
    "perimeter": "panjang keliling inti sel",
    "area": "luas inti sel",
    "smoothness": "variasi lokal panjang radius (kehalusan tepi)",
    "compactness": "kekompakan bentuk (keliling² / luas − 1)",
    "concavity": "tingkat keparahan bagian cekung pada kontur",
    "concave points": "jumlah bagian cekung pada kontur inti sel",
    "symmetry": "kesimetrisan bentuk inti sel",
    "fractal_dimension": "kerumitan tepi inti sel (aproksimasi garis pantai − 1)",
}
SUF_DESC = {"mean": "rata-rata semua sel pada sampel", "se": "galat baku antar sel", "worst": "rata-rata tiga nilai terbesar pada sampel"}


def _base_suffix(f: str):
    base, suf = f.rsplit("_", 1)
    return base, suf


def _step(lo: float, hi: float) -> float:
    return float(10 ** (np.floor(np.log10(max(hi - lo, 1e-6))) - 2))


def _inputs_from_state(feats):
    return {f: float(st.session_state[f"inp_{f}"]) for f in feats}


def _summary_html(res: dict, inputs: dict, cfg: dict, case_id: str, when: str) -> str:
    lab = cfg["feature_labels"]
    zc = C.ZONE_COLOR[res["zone"]]
    zs = C.ZONE_SOFT[res["zone"]]
    rows = "".join(f"<tr><td>{html.escape(lab[f])}</td><td style='text-align:right'>{v:g}</td></tr>" for f, v in inputs.items())
    contrib = res["contributions"]
    crow = "".join(f"<tr><td>{html.escape(lab[f])}</td><td style='text-align:right'>{v:+.2f}</td></tr>" for f, v in contrib.items())
    warns = "".join(f"<li>{html.escape(w)}</li>" for w in res["warnings"]) or "<li>Tidak ada peringatan input.</li>"
    return f"""<!doctype html><html lang="id"><head><meta charset="utf-8"><title>Ringkasan kasus — TUMOLYTICS</title>
<style>body{{font-family:Inter,Segoe UI,Arial,sans-serif;color:#26364A;max-width:760px;margin:30px auto;padding:0 18px}}
h1{{color:#1F3A5A;margin-bottom:0}} .tag{{color:#6C7D91;font-size:13px}} .zone{{background:{zs};border:2px solid {zc};border-radius:16px;padding:16px 20px;margin:16px 0}}
.zone b{{font-size:20px}} table{{border-collapse:collapse;width:100%;margin:8px 0 18px}} td,th{{border-bottom:1px solid #E2EBF5;padding:6px 8px;text-align:left}}
.disc{{background:#F5F9FE;border-left:4px solid #7BA7D9;padding:10px 14px;border-radius:8px;font-size:13px;color:#6C7D91}}</style></head><body>
<h1>TUMOLYTICS</h1><div class="tag">Tumor Data Intelligence · Transforming Data into Understanding</div>
<h2>Ringkasan Hasil Satu Kasus</h2>
<p><b>Kode kasus:</b> {html.escape(case_id or '-')} &nbsp; <b>Waktu:</b> {when}</p>
<div class="zone"><b>{html.escape(res['zone_text'])}</b><br>Estimasi probabilitas ganas: {C.fmt_pct(res['p'])}</div>
<p>{html.escape(res['sentence'])}</p>
<h3>Pengukuran yang dimasukkan</h3><table>{rows}</table>
<h3>Kontribusi tiap pengukuran (log-odds, + mendekati ganas)</h3><table>{crow}</table>
<h3>Peringatan input</h3><ul>{warns}</ul>
<div class="disc">{html.escape(cfg['disclaimer'])}</div></body></html>"""


def _gauge(p: float, cfg: dict):
    tl, th = cfg["thresholds"]["t_low"] * 100, cfg["thresholds"]["t_high"] * 100
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".1f", "font": {"size": 34}},
        title={"text": "Estimasi probabilitas ganas", "font": {"size": 14}},
        gauge={"axis": {"range": [0, 100], "tickwidth": 1}, "bar": {"color": "#3D5A80", "thickness": 0.22},
               "bgcolor": "white", "borderwidth": 0,
               "steps": [{"range": [0, tl], "color": C.ZONE_COLOR["hijau"]},
                         {"range": [tl, th], "color": C.ZONE_COLOR["kuning"]},
                         {"range": [th, 100], "color": C.ZONE_COLOR["merah"]}]}))
    C.style_fig(fig, MODE, height=250)
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=0))
    return fig


def _contrib_fig(res, cfg):
    c = res["contributions"].sort_values()
    lab = [cfg["feature_labels"][f] for f in c.index]
    pal = C.PALETTES[MODE]
    fig = go.Figure(go.Bar(x=c.values, y=lab, orientation="h",
                           marker_color=[pal["cls_m"] if v > 0 else pal["cls_b"] for v in c.values],
                           hovertemplate="%{y}<br>kontribusi %{x:+.2f}<extra></extra>"))
    fig.update_layout(title="Pengukuran mana yang mendorong hasil?", xaxis_title="← menahan ke arah ganas  |  mendorong ke arah ganas →")
    return C.style_fig(fig, MODE, height=300)


def _pct_fig(res):
    d = res["percentiles"].iloc[::-1]
    pal = C.PALETTES[MODE]
    fig = go.Figure()
    fig.add_bar(y=d["label"], x=d["persentil_vs_jinak"], orientation="h", name="vs kasus jinak (referensi)", marker_color=pal["cls_b"])
    fig.add_bar(y=d["label"], x=d["persentil_vs_ganas"], orientation="h", name="vs kasus ganas (referensi)", marker_color=pal["cls_m"])
    fig.add_vline(x=50, line_dash="dot", line_color="#999")
    fig.add_vline(x=90, line_dash="dash", line_color="#999")
    fig.update_layout(barmode="group", title="Posisi nilai kasus di antara data referensi",
                      xaxis=dict(range=[0, 100], title="Persentil (50 = tengah, 90 = tinggi)"))
    return C.style_fig(fig, MODE, height=330, legend_bottom=True)


# ------------------------------------------------------------------ halaman
def page_periksa(A, cfg):
    ih = C.helpers()
    feats = A["features"]
    lab = cfg["feature_labels"]
    ranges = cfg["valid_ranges"]
    ref = A["ref"]
    ex = C.read_csv("contoh_kasus.csv")

    for f in feats:
        st.session_state.setdefault(f"inp_{f}", float(round(ref[f].median(), 4)))
    st.session_state.setdefault("case_id", "")

    def _load_example():
        name = st.session_state["ex_pick"]
        if name.startswith("—"):
            return
        row = ex[ex["nama_contoh"] == name].iloc[0]
        for f in feats:
            st.session_state[f"inp_{f}"] = float(row[f])
        st.session_state["case_id"] = f"Contoh #{int(row['id'])}"

    left, right = st.columns([0.9, 1.4], gap="large")
    with left:
        st.markdown("### Input pengukuran")
        st.caption("Masukkan hasil pengukuran inti sel dari analisis citra FNA. Gunakan **titik** sebagai pemisah desimal.")
        st.selectbox("Isi cepat dengan contoh kasus (dari set uji)", ["— isi manual —"] + ex["nama_contoh"].tolist(),
                     key="ex_pick", on_change=_load_example)
        with st.form("form_kasus"):
            st.text_input("Kode kasus (opsional)", key="case_id", placeholder="mis. Pasien-001")
            for f in feats:
                lo, hi = ranges[f]
                st.number_input(lab[f], min_value=0.0, step=_step(lo, hi), format="%.4f", key=f"inp_{f}",
                                help=f"Rentang pada data referensi: {lo:g} – {hi:g}")
            go_btn = st.form_submit_button("Analisis kasus", type="primary", width="stretch")

    if go_btn:
        vals = _inputs_from_state(feats)
        res = ih.analyze_case(A, vals)
        when = datetime.now().strftime("%Y-%m-%d %H:%M")
        st.session_state["last"] = dict(res=res, inputs=vals, case_id=st.session_state.get("case_id", ""), when=when)
        hist = st.session_state.setdefault("riwayat", [])
        hist.append({"waktu": when, "kode_kasus": st.session_state.get("case_id", "") or f"#{len(hist) + 1}",
                     "p_ganas": round(res["p"], 4), "zona": res["zone"], **{f: v for f, v in vals.items()}})

    with right:
        last = st.session_state.get("last")
        if not last:
            st.markdown('<div class="tml-soft"><b>Belum ada hasil.</b><br>Isi pengukuran di kiri (atau pilih contoh kasus) lalu tekan '
                        '<b>Analisis kasus</b>. Hasil berupa zona keputusan, alasan singkat, posisi kasus di data referensi, dan kasus serupa.</div>',
                        unsafe_allow_html=True)
            st.markdown("#### Arti tiga zona")
            for z, t, d in [("hijau", cfg["zone_text"]["hijau"], "Estimasi probabilitas ganas rendah."),
                            ("kuning", cfg["zone_text"]["kuning"], "Model tidak cukup pasti; dianjurkan evaluasi lanjutan."),
                            ("merah", cfg["zone_text"]["merah"], "Estimasi probabilitas ganas tinggi; dianjurkan evaluasi lanjutan.")]:
                st.markdown(f'<div class="zone-card" style="background:{C.ZONE_SOFT[z]};border-color:{C.ZONE_COLOR[z]}">'
                            f'<div class="zt">{C.ZONE_ICON[z]} {t}</div><div class="zp">{d}</div></div>', unsafe_allow_html=True)
            return
        res, vals = last["res"], last["inputs"]
        z = res["zone"]
        st.markdown(f"### Hasil — {last['case_id'] or 'kasus tanpa kode'}")
        st.markdown(f'<div class="zone-card" style="background:{C.ZONE_SOFT[z]};border-color:{C.ZONE_COLOR[z]}">'
                    f'<div class="zt">{C.ZONE_ICON[z]} {res["zone_text"]}</div>'
                    f'<div class="zp">Estimasi probabilitas ganas: <b>{C.fmt_pct(res["p"])}</b> · diperiksa {last["when"]}</div></div>',
                    unsafe_allow_html=True)
        for w in res["warnings"]:
            st.warning(w, icon="⚠️")
        st.markdown(f"**Alasan singkat.** {res['sentence']}")
        if res["flag_menonjol"]:
            st.info("Catatan: walau berada di zona hijau, beberapa pengukuran lebih tinggi dari 90% kasus jinak pada data referensi ("
                    + ", ".join(res["fitur_menonjol"]) + "). Ini penanda heuristik untuk kewaspadaan, bukan temuan klinis.", icon="ℹ️")
        # kecocokan dengan contoh (untuk demonstrasi)
        for _, r in ex.iterrows():
            if all(abs(r[f] - vals[f]) < 1e-9 for f in vals):
                st.caption(f"Kasus ini berasal dari set uji; label di data penelitian: **{r['diagnosis_sebenarnya']}** (hanya untuk demonstrasi).")
                break
        c1, c2 = st.columns([1, 1])
        with c1:
            st.plotly_chart(_gauge(res["p"], cfg), width="stretch")
        with c2:
            sim = res["similar"]
            n_m = int((sim["Diagnosis"] == "Ganas").sum())
            st.markdown("**Lima kasus serupa di data referensi**")
            st.markdown(f"<div class='tml-note'>Dari 5 kasus paling mirip: <b>{n_m} ganas</b>, <b>{5 - n_m} jinak</b>.</div>", unsafe_allow_html=True)
            show = sim.rename(columns={"id": "ID sampel", "Diagnosis": "Diagnosis di data", "jarak": "Jarak (kecil = mirip)"})
            st.dataframe(show.round(2), hide_index=True, width="stretch")
        t1, t2 = st.tabs(["Pengukuran pendorong", "Posisi di data referensi"])
        with t1:
            st.plotly_chart(_contrib_fig(res, cfg), width="stretch")
        with t2:
            st.plotly_chart(_pct_fig(res), width="stretch")
        st.download_button("⬇️ Unduh ringkasan kasus (HTML, bisa dicetak ke PDF)",
                           _summary_html(res, vals, cfg, last["case_id"], last["when"]).encode("utf-8"),
                           file_name=f"ringkasan_kasus_{(last['case_id'] or 'kasus').replace(' ', '_')}.html", mime="text/html")


@st.cache_resource(show_spinner=False)
def _pca_map():
    from sklearn.decomposition import PCA
    A = C.get_artifacts()
    scaler = A["explainer"].named_steps["scaler"]
    Z = scaler.transform(A["ref"][A["features"]])
    pca = PCA(n_components=2, random_state=42).fit(Z)
    return pca, pca.transform(Z)


def page_peta(A, cfg):
    feats, lab, ref = A["features"], cfg["feature_labels"], A["ref"]
    st.markdown("### Peta posisi kasus di antara data referensi")
    st.caption(f"Setiap titik adalah satu sampel referensi (data latih, n = {len(ref)}). Bintang menunjukkan kasus terakhir yang dianalisis.")
    mode = st.radio("Tampilan", ["Ringkasan 2D (PCA)", "Pilih dua pengukuran"], horizontal=True)
    last = st.session_state.get("last")
    pal = C.PALETTES[MODE]
    scaler = A["explainer"].named_steps["scaler"]
    if mode.startswith("Ringkasan"):
        pca, coords = _pca_map()
        xs, ys = coords[:, 0], coords[:, 1]
        xt = f"PC1 ({pca.explained_variance_ratio_[0]:.0%} varians)"
        yt = f"PC2 ({pca.explained_variance_ratio_[1]:.0%} varians)"
        case_xy = None
        if last:
            Xc = pd.DataFrame([last["inputs"]])[feats]
            case_xy = pca.transform(scaler.transform(Xc))[0]
    else:
        c1, c2 = st.columns(2)
        fx = c1.selectbox("Sumbu X", feats, index=0, format_func=lambda f: lab[f])
        fy = c2.selectbox("Sumbu Y", feats, index=min(1, len(feats) - 1), format_func=lambda f: lab[f])
        xs, ys = ref[fx].values, ref[fy].values
        xt, yt = lab[fx], lab[fy]
        case_xy = (last["inputs"][fx], last["inputs"][fy]) if last else None
    fig = go.Figure()
    for name, col in [("Jinak", pal["cls_b"]), ("Ganas", pal["cls_m"])]:
        m = (ref["Diagnosis"] == name).values
        fig.add_trace(go.Scatter(x=xs[m], y=ys[m], mode="markers", name=name, marker=dict(size=8, color=col, opacity=.65, line=dict(width=0)),
                                 text=[f"ID {i}" for i in ref.loc[m, "id"]], hovertemplate="%{text}<br>" + name + "<extra></extra>"))
    if case_xy is not None:
        zc = C.ZONE_COLOR[last["res"]["zone"]]
        fig.add_trace(go.Scatter(x=[case_xy[0]], y=[case_xy[1]], mode="markers+text", name="Kasus ini",
                                 marker=dict(size=22, symbol="star", color=zc, line=dict(width=2, color="#26364A")),
                                 text=[last["case_id"] or "Kasus ini"], textposition="top center"))
    fig.update_layout(title="Peta kasus", xaxis_title=xt, yaxis_title=yt)
    st.plotly_chart(C.style_fig(fig, MODE, height=560, legend_bottom=True), width="stretch")
    if not last:
        st.info("Analisis satu kasus di menu **Periksa Kasus** agar posisinya muncul di peta.", icon="ℹ️")


def _batch(A, cfg, df: pd.DataFrame):
    feats, lab = A["features"], cfg["feature_labels"]
    X = df[feats].apply(pd.to_numeric, errors="coerce")
    valid = X.notna().all(axis=1)
    out = pd.DataFrame({"id": (df["id"] if "id" in df.columns else pd.Series(np.arange(1, len(df) + 1))).astype(str).str.replace(r"\.0$", "", regex=True).values})
    out["probabilitas_ganas"] = np.nan
    out["zona"] = "tidak valid"
    out["peringatan"] = ""
    if valid.any():
        Xv = X[valid]
        p = A["model"].predict_proba(Xv)[:, 1]
        t = cfg["thresholds"]
        out.loc[valid, "probabilitas_ganas"] = p
        out.loc[valid, "zona"] = np.where(p < t["t_low"], "hijau", np.where(p > t["t_high"], "merah", "kuning"))
        iso_bad = A["iso"].decision_function(Xv) < cfg["iso_threshold"]
        warns = []
        for i, (_, r) in enumerate(Xv.iterrows()):
            w = []
            for f in feats:
                lo, hi = cfg["valid_ranges"][f]
                s = 0.1 * (hi - lo)
                if r[f] < lo - s or r[f] > hi + s:
                    w.append(f"{lab[f]} di luar rentang")
            if iso_bad[i]:
                w.append("kombinasi tidak lazim")
            warns.append("; ".join(w))
        out.loc[valid, "peringatan"] = warns
    out.loc[~valid, "peringatan"] = "nilai kosong atau bukan angka (gunakan titik sebagai desimal)"
    return pd.concat([out, X], axis=1)


def page_batch(A, cfg):
    feats = A["features"]
    lab = cfg["feature_labels"]
    st.markdown("### Unggah banyak kasus sekaligus")
    st.caption("Unggah CSV berisi satu baris per kasus. Kolom yang dibutuhkan memakai nama teknis di bawah; kolom `id` bersifat opsional.")
    ex = C.read_csv("contoh_kasus.csv")
    tmpl = ex[["id"] + feats].copy()
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.download_button("⬇️ Unduh templat CSV (berisi 3 contoh)", tmpl.to_csv(index=False).encode("utf-8"), file_name="templat_kasus.csv", mime="text/csv")
        st.markdown("**Kolom yang dibutuhkan**")
        st.dataframe(pd.DataFrame({"nama kolom": feats, "arti": [lab[f] for f in feats]}), hide_index=True, width="stretch")
    with c2:
        up = st.file_uploader("Unggah berkas CSV", type=["csv"])
        if up is None:
            st.markdown('<div class="tml-soft">Belum ada berkas. Coba unduh templat, ubah nilainya, lalu unggah kembali.</div>', unsafe_allow_html=True)
            return
        try:
            df = pd.read_csv(up, sep=None, engine="python")
        except Exception as e:  # noqa: BLE001
            st.error(f"Berkas tidak dapat dibaca: {e}")
            return
        miss = [f for f in feats if f not in df.columns]
        if miss:
            st.error("Kolom berikut tidak ditemukan: " + ", ".join(miss))
            return
        res = _batch(A, cfg, df)
        n = len(res)
        cnt = res["zona"].value_counts()
        k = st.columns(4)
        for col, (z, t) in zip(k, [("hijau", "🟢 Cenderung jinak"), ("kuning", "🟡 Tidak pasti"), ("merah", "🔴 Cenderung ganas"), ("tidak valid", "⚪ Tidak valid")]):
            col.markdown(C.kpi(t, str(int(cnt.get(z, 0))), f"{100 * cnt.get(z, 0) / n:.0f}% dari {n} kasus"), unsafe_allow_html=True)
        order = ["hijau", "kuning", "merah", "tidak valid"]
        colors = [C.ZONE_COLOR["hijau"], C.ZONE_COLOR["kuning"], C.ZONE_COLOR["merah"], "#C9D2DC"]
        fig = go.Figure(go.Pie(labels=order, values=[int(cnt.get(z, 0)) for z in order], hole=.55, marker=dict(colors=colors), sort=False, textinfo="label+value"))
        fig.update_layout(title="Sebaran zona", showlegend=False)
        st.plotly_chart(C.style_fig(fig, MODE, height=300), width="stretch")
    st.markdown("#### Hasil per kasus")
    show = res.copy()
    show["zona"] = show["zona"].map(lambda z: f"{C.ZONE_ICON.get(z, '⚪')} {z}")
    show["probabilitas_ganas"] = show["probabilitas_ganas"].map(lambda v: "" if pd.isna(v) else C.fmt_pct(v))
    st.dataframe(show[["id", "zona", "probabilitas_ganas", "peringatan"]], hide_index=True, width="stretch")
    st.download_button("⬇️ Unduh hasil lengkap (CSV)", res.to_csv(index=False).encode("utf-8-sig"), file_name="hasil_zona_kasus.csv", mime="text/csv")


def page_riwayat(A, cfg):
    st.markdown("### Riwayat kasus pada sesi ini")
    st.caption("Riwayat hanya tersimpan selama sesi browser ini dan hilang saat halaman ditutup atau dimuat ulang.")
    hist = st.session_state.get("riwayat", [])
    if not hist:
        st.markdown('<div class="tml-soft">Belum ada kasus yang dianalisis di sesi ini.</div>', unsafe_allow_html=True)
        return
    df = pd.DataFrame(hist)
    k = st.columns(4)
    cnt = df["zona"].value_counts()
    k[0].markdown(C.kpi("Total kasus", str(len(df))), unsafe_allow_html=True)
    for col, z, t in zip(k[1:], ["hijau", "kuning", "merah"], ["🟢 Hijau", "🟡 Kuning", "🔴 Merah"]):
        col.markdown(C.kpi(t, str(int(cnt.get(z, 0)))), unsafe_allow_html=True)
    fig = go.Figure(go.Scatter(x=np.arange(1, len(df) + 1), y=df["p_ganas"] * 100, mode="lines+markers",
                               marker=dict(size=12, color=[C.ZONE_COLOR[z] for z in df["zona"]], line=dict(width=1, color="#fff")),
                               line=dict(color="#B8C7D9"), text=df["kode_kasus"], hovertemplate="%{text}<br>%{y:.1f}%<extra></extra>"))
    t = cfg["thresholds"]
    fig.add_hrect(y0=0, y1=t["t_low"] * 100, fillcolor=C.ZONE_COLOR["hijau"], opacity=.12, line_width=0)
    fig.add_hrect(y0=t["t_low"] * 100, y1=t["t_high"] * 100, fillcolor=C.ZONE_COLOR["kuning"], opacity=.12, line_width=0)
    fig.add_hrect(y0=t["t_high"] * 100, y1=100, fillcolor=C.ZONE_COLOR["merah"], opacity=.12, line_width=0)
    fig.update_layout(title="Estimasi probabilitas ganas tiap kasus (urut waktu analisis)", xaxis_title="Urutan kasus", yaxis_title="Probabilitas ganas (%)", yaxis_range=[0, 100])
    st.plotly_chart(C.style_fig(fig, MODE, height=320), width="stretch")
    show = df.copy()
    show["zona"] = show["zona"].map(lambda z: f"{C.ZONE_ICON[z]} {z}")
    show["p_ganas"] = show["p_ganas"].map(C.fmt_pct)
    st.dataframe(show[["waktu", "kode_kasus", "zona", "p_ganas"]], hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Unduh riwayat (CSV)", df.to_csv(index=False).encode("utf-8-sig"), file_name="riwayat_kasus.csv", mime="text/csv")
    if c2.button("🗑️ Hapus riwayat"):
        st.session_state["riwayat"] = []
        st.rerun()


def page_cara(A, cfg):
    st.markdown("### Cara membaca hasil dan batasannya")
    t = cfg["thresholds"]
    tg = cfg["targets"]
    zs = cfg["keselamatan_zona"]["uji"]
    n_uji = cfg["metrik_uji_ambang_0.5"]["n_uji"]
    c1, c2, c3 = st.columns(3)
    for col, z, d in [(c1, "hijau", f"Probabilitas ganas di bawah {t['t_low']:.0%}. Ditetapkan agar paling banyak {1 - tg['sensitivitas_zona_hijau']:.0%} kasus ganas jatuh di zona ini (pada data latih)."),
                      (c2, "kuning", f"Probabilitas antara {t['t_low']:.0%} dan {t['t_high']:.0%}. Model sengaja tidak memaksa jawab; dianjurkan evaluasi lanjutan."),
                      (c3, "merah", f"Probabilitas di atas {t['t_high']:.0%}. Ditetapkan agar sedikitnya {tg['presisi_zona_merah']:.0%} kasus di zona ini ganas (pada data latih).")]:
        col.markdown(f'<div class="zone-card" style="background:{C.ZONE_SOFT[z]};border-color:{C.ZONE_COLOR[z]}"><div class="zt">{C.ZONE_ICON[z]} {cfg["zone_text"][z]}</div>'
                     f'<div class="zp">{d}</div></div>', unsafe_allow_html=True)
    st.markdown("#### Seberapa bisa diandalkan? (uji pada kasus yang tidak dipakai melatih model)")
    k = st.columns(4)
    k[0].markdown(C.kpi("Kasus uji", str(n_uji), f"{zs['n_ganas']} ganas"), unsafe_allow_html=True)
    k[1].markdown(C.kpi("Ganas di zona hijau", f"{zs['ganas_di_hijau']} / {zs['n_ganas']}", "kasus ganas yang terlewat"), unsafe_allow_html=True)
    k[2].markdown(C.kpi("Jinak di zona merah", f"{zs['jinak_di_merah']} / {zs['n_merah']}", "ditandai ganas padahal jinak"), unsafe_allow_html=True)
    k[3].markdown(C.kpi("Kasus di zona kuning", f"{zs['persen_kuning']:.0f}%", "perlu evaluasi lanjutan"), unsafe_allow_html=True)
    st.markdown(f'<div class="tml-note">Jumlah kasus uji kecil ({n_uji}), sehingga angka ini punya ketidakpastian yang besar. Rincian statistik tersedia di Mode Statistik.</div>', unsafe_allow_html=True)

    st.markdown("#### Arti pengukuran yang dipakai")
    rows = []
    for f in A["features"]:
        b, s = _base_suffix(f)
        rows.append({"Pengukuran": cfg["feature_labels"][f], "Yang diukur": BASE_DESC.get(b, "-"), "Versi": SUF_DESC.get(s, "-")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("#### Hal yang perlu diingat")
    st.markdown(
        "- Hasil ini **estimasi model**, bukan diagnosis. Pemeriksaan benjolan umumnya menggabungkan pemeriksaan fisik, pencitraan, dan pemeriksaan sampel sel atau jaringan.\n"
        "- Model dilatih pada dataset publik yang kecil (569 sampel) dan retrospektif, tanpa validasi eksternal.\n"
        "- Data hanya berisi label jinak atau ganas: tidak ada grade, stadium, maupun data pertumbuhan dari waktu ke waktu.\n"
        "- Proporsi kasus di data (±63% jinak, ±37% ganas) bukan angka kejadian di populasi, sehingga probabilitas tidak dapat dibaca sebagai risiko seseorang.\n"
        "- Ambang zona adalah ambang statistik proyek akademik, bukan ambang klinis.\n"
        "- Zona hijau bukan berarti diabaikan: tumor jinak pun dapat dipantau oleh dokter.")
    with st.expander("Istilah"):
        st.markdown("- **Tumor jinak (benign):** massa sel yang bukan kanker.\n- **Tumor ganas (malignant):** kanker.\n"
                    "- **Persentil:** posisi nilai dalam urutan data; persentil 90 berarti lebih tinggi dari 90% kasus pembanding.\n"
                    "- **Kasus serupa:** sampel referensi dengan pola pengukuran paling mirip (bukan prediksi).")


def render():
    try:
        A = C.get_artifacts()
    except Exception as e:  # noqa: BLE001
        C.show_error_missing_artifacts(e)
        return
    cfg = A["cfg"]
    page = st.pills("Menu", PAGES, default=PAGES[0], key="page_dokter", label_visibility="collapsed") or PAGES[0]
    if page == PAGES[0]:
        page_periksa(A, cfg)
    elif page == PAGES[1]:
        page_peta(A, cfg)
    elif page == PAGES[2]:
        page_batch(A, cfg)
    elif page == PAGES[3]:
        page_riwayat(A, cfg)
    else:
        page_cara(A, cfg)
    C.disclaimer_box()
