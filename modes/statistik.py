"""Mode Statistik: 'dapur' analisis, angka mentah dan interaktif."""
from __future__ import annotations

import json
import platform

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import common as C

MODE = "Statistik"
PAGES = ["🏠 Ringkasan", "🔎 Data & EDA", "🧪 Uji Statistik", "🎯 Seleksi Fitur", "⚖️ Perbandingan Model",
         "🎚️ Evaluasi & Zona", "🧠 Interpretasi", "🧩 Clustering", "📚 Metodologi & Berkas"]
STEPS = ["0 Muat & validasi data", "1 Preprocessing", "2 Statistik deskriptif & visualisasi", "3 Seleksi & ekstraksi fitur",
         "4 Pemodelan (nested CV)", "5 Evaluasi & kalibrasi", "6 Zona keputusan", "7 Interpretasi", "8 Clustering",
         "9 Pemeriksa input", "10 Ekspor artefak & deployment"]


def _cc():
    return C.class_colors(MODE)


def page_ringkasan(A, cfg):
    d = C.get_dataset()
    tm = cfg["metrik_uji_ambang_0.5"]
    zs = cfg["keselamatan_zona"]["uji"]
    st.markdown("### Ringkasan proyek")
    st.markdown('<div class="tml-pinkcard">Klasifikasi massa payudara <b>jinak vs ganas</b> dari ukuran dan bentuk inti sel (WDBC, 569 sampel, 30 fitur). '
                'Fokus: sensitivitas terhadap tumor ganas, probabilitas terkalibrasi, dan <b>zona keputusan</b> tiga tingkat.</div>', unsafe_allow_html=True)
    k = st.columns(4)
    k[0].markdown(C.kpi("Data", f"{len(d)}", f"{int((d['diagnosis_kode'] == 'M').sum())} ganas · {int((d['diagnosis_kode'] == 'B').sum())} jinak"), unsafe_allow_html=True)
    k[1].markdown(C.kpi("Fitur dipakai", f"{len(cfg['features'])} / {len(cfg['all_features'])}", "hasil seleksi di Tahap 3"), unsafe_allow_html=True)
    k[2].markdown(C.kpi("Model final", cfg["model"]["nama"], f"kalibrasi: {cfg['model']['kalibrasi']}"), unsafe_allow_html=True)
    k[3].markdown(C.kpi("Ambang zona", f"{cfg['thresholds']['t_low']:.3f} · {cfg['thresholds']['t_high']:.3f}", "t_low · t_high"), unsafe_allow_html=True)
    st.markdown("")
    k = st.columns(4)
    k[0].markdown(C.kpi("Recall ganas (uji, 0,5)", f"{tm['recall_ganas']:.3f}", f"CI95 {tm['recall_CI95'][0]:.2f}–{tm['recall_CI95'][1]:.2f}"), unsafe_allow_html=True)
    k[1].markdown(C.kpi("Spesifisitas (uji, 0,5)", f"{tm['spesifisitas']:.3f}", f"CI95 {tm['spesifisitas_CI95'][0]:.2f}–{tm['spesifisitas_CI95'][1]:.2f}"), unsafe_allow_html=True)
    k[2].markdown(C.kpi("ROC-AUC (uji)", f"{tm['roc_auc']:.3f}", f"CI95 {tm['roc_auc_CI95'][0]:.3f}–{tm['roc_auc_CI95'][1]:.3f}"), unsafe_allow_html=True)
    k[3].markdown(C.kpi("Zona (uji)", f"{zs['ganas_di_hijau']} ganas di hijau", f"{zs['persen_kuning']:.1f}% di zona kuning"), unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1.2], gap="large")
    with c1:
        st.markdown("#### Alur analisis")
        st.markdown("".join(f'<div class="tml-soft" style="padding:6px 12px;margin-bottom:5px">Tahap {s}</div>' for s in STEPS), unsafe_allow_html=True)
    with c2:
        st.markdown("#### Fitur yang dipakai model")
        co = C.read_csv("koefisien_explainer_lr.csv")
        show = co[["label", "koefisien_standar", "odds_ratio_per_1SD"]].rename(
            columns={"label": "Fitur", "koefisien_standar": "Koefisien (z)", "odds_ratio_per_1SD": "Odds ratio / +1 SD"})
        st.dataframe(show.round(3), hide_index=True, width="stretch")
        st.markdown("#### Aturan yang ditetapkan di muka")
        st.markdown("- **Seleksi fitur:** k terkecil dengan AUC dan F2 setara 30 fitur (toleransi 0,005 dan 0,01).\n"
                    "- **Model final:** F2 tertinggi; bila selisih ≤ 0,01, pilih yang paling mudah dijelaskan.\n"
                    f"- **Zona:** sensitivitas zona hijau ≥ {cfg['targets']['sensitivitas_zona_hijau']:.0%}, presisi zona merah ≥ {cfg['targets']['presisi_zona_merah']:.0%} (probabilitas out-of-fold data latih).")
    cur = {"python": platform.python_version()}
    try:
        import sklearn
        cur["scikit-learn"] = sklearn.__version__
    except Exception:  # noqa: BLE001
        pass
    trained = cfg["versi"].get("scikit-learn")
    if trained and cur.get("scikit-learn") and trained != cur["scikit-learn"]:
        st.warning(f"Versi scikit-learn saat ini ({cur['scikit-learn']}) berbeda dari saat pelatihan ({trained}). Samakan di requirements.txt.")


def page_eda(A, cfg):
    d = C.get_dataset()
    feats = cfg["all_features"]
    lab = cfg["feature_labels"]
    st.markdown("### Eksplorasi data")
    f1, f2, f3 = st.columns([1.2, 1, 1])
    f = f1.selectbox("Fitur", feats, index=feats.index("radius_worst") if "radius_worst" in feats else 0, format_func=lambda x: lab[x])
    kelas = f2.multiselect("Kelas", ["Jinak", "Ganas"], default=["Jinak", "Ganas"])
    split = f3.selectbox("Himpunan data", ["Semua", "latih", "uji"])
    dd = d[d["diagnosis"].isin(kelas)]
    if split != "Semua":
        dd = dd[dd["split"] == split]
    if dd.empty:
        st.info("Tidak ada data untuk filter ini.")
        return
    cc = _cc()
    t1, t2, t3 = st.tabs(["Distribusi", "Sebaran dua fitur", "Korelasi"])
    with t1:
        kind = st.radio("Jenis grafik", ["Violin", "Box", "Histogram", "ECDF"], horizontal=True)
        if kind == "Violin":
            fig = px.violin(dd, x="diagnosis", y=f, color="diagnosis", box=True, points="all", color_discrete_map=cc, category_orders={"diagnosis": ["Jinak", "Ganas"]})
        elif kind == "Box":
            fig = px.box(dd, x="diagnosis", y=f, color="diagnosis", points="all", color_discrete_map=cc, category_orders={"diagnosis": ["Jinak", "Ganas"]})
        elif kind == "Histogram":
            fig = px.histogram(dd, x=f, color="diagnosis", barmode="overlay", opacity=.65, nbins=40, marginal="box", color_discrete_map=cc)
        else:
            fig = px.ecdf(dd, x=f, color="diagnosis", color_discrete_map=cc)
        fig.update_layout(title=f"{lab[f]} menurut diagnosis")
        st.plotly_chart(C.style_fig(fig, MODE, height=430), width="stretch")
        g = dd.groupby("diagnosis")[f]
        stats = pd.DataFrame({"n": g.count(), "rata-rata": g.mean(), "SD": g.std(), "median": g.median(),
                              "IQR": g.quantile(.75) - g.quantile(.25), "min": g.min(), "maks": g.max(), "skewness": g.skew()})
        st.dataframe(stats.round(4), width="stretch")
    with t2:
        c1, c2 = st.columns(2)
        fx = c1.selectbox("Sumbu X", feats, index=feats.index("radius_worst") if "radius_worst" in feats else 0, format_func=lambda x: lab[x], key="eda_x")
        fy = c2.selectbox("Sumbu Y", feats, index=feats.index("concave points_mean") if "concave points_mean" in feats else 1, format_func=lambda x: lab[x], key="eda_y")
        fig = px.scatter(dd, x=fx, y=fy, color="diagnosis", color_discrete_map=cc, opacity=.7, marginal_x="box", marginal_y="box", hover_data=["id", "split"])
        st.plotly_chart(C.style_fig(fig, MODE, height=520), width="stretch")
        rho = dd[[fx, fy]].corr(method="spearman").iloc[0, 1]
        st.caption(f"Korelasi Spearman antara kedua fitur pada data terfilter: **{rho:.3f}**")
    with t3:
        c1, c2 = st.columns(2)
        sub = c1.radio("Himpunan fitur", ["Semua 30 fitur", "Fitur yang dipakai model"], horizontal=True)
        meth = c2.radio("Metode", ["spearman", "pearson"], horizontal=True)
        cols = feats if sub.startswith("Semua") else cfg["features"]
        cm = dd[cols].corr(method=meth)
        fig = px.imshow(cm.values, x=[lab[c] for c in cols], y=[lab[c] for c in cols], color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        fig.update_layout(title=f"Matriks korelasi ({meth})")
        st.plotly_chart(C.style_fig(fig, MODE, height=700 if len(cols) > 10 else 460), width="stretch")


def page_uji(A, cfg):
    st.markdown("### Uji statistik per fitur (Mann-Whitney U, Cliff's delta, FDR)")
    t = C.read_csv("uji_mannwhitney_fdr.csv")
    lab = cfg["feature_labels"]
    t["label"] = t["fitur"].map(lab)
    t["ukuran_efek"] = pd.cut(t["cliffs_delta"].abs(), [-1, .147, .33, .474, 2], labels=["diabaikan", "kecil", "sedang", "besar"])
    c1, c2 = st.columns([1, 1])
    alpha = c1.slider("Batas FDR", 0.001, 0.2, 0.05, 0.001)
    topn = c2.slider("Tampilkan N fitur terbesar", 5, 30, 15)
    t["signifikan"] = t["p_FDR"] < alpha
    st.markdown(f'<div class="tml-pinkcard"><b>{int(t["signifikan"].sum())}</b> dari {len(t)} fitur signifikan pada FDR {alpha:.3f}. '
                f'Fitur dengan efek besar: <b>{int((t["ukuran_efek"] == "besar").sum())}</b>.</div>', unsafe_allow_html=True)
    tt = t.sort_values("cliffs_delta", key=lambda s: s.abs(), ascending=False).head(topn).sort_values("cliffs_delta")
    pal = C.PALETTES[MODE]
    fig = go.Figure(go.Bar(x=tt["cliffs_delta"], y=tt["label"], orientation="h", marker_color=[pal["cls_m"] if v > 0 else pal["cls_b"] for v in tt["cliffs_delta"]],
                           hovertemplate="%{y}<br>delta %{x:.3f}<extra></extra>"))
    fig.update_layout(title="Cliff's delta (positif: nilai lebih besar pada tumor ganas)", xaxis_title="Cliff's delta")
    st.plotly_chart(C.style_fig(fig, MODE, height=max(320, 26 * topn + 90)), width="stretch")
    vol = t.copy()
    vol["-log10 p_FDR"] = -np.log10(vol["p_FDR"].clip(lower=1e-300))
    fig = px.scatter(vol, x="cliffs_delta", y="-log10 p_FDR", color="ukuran_efek", hover_name="label",
                     color_discrete_sequence=["#C9D2DC", "#A9CCF2", "#F6B9C8", "#D96C8C"], category_orders={"ukuran_efek": ["diabaikan", "kecil", "sedang", "besar"]})
    fig.add_hline(y=-np.log10(alpha), line_dash="dash", line_color="#888")
    fig.update_layout(title="Plot gunung berapi: besar efek vs signifikansi")
    st.plotly_chart(C.style_fig(fig, MODE, height=420), width="stretch")
    st.dataframe(t[["label", "median_jinak", "median_ganas", "cliffs_delta", "ukuran_efek", "p_value", "p_FDR", "signifikan"]].round(6), hide_index=True, width="stretch")


def page_seleksi(A, cfg):
    st.markdown("### Seleksi dan ekstraksi fitur (hanya data latih)")
    lab = cfg["feature_labels"]
    rk = C.read_csv("peringkat_fitur_data_latih.csv")
    rk["label"] = rk["fitur"].map(lab)
    sel = set(cfg["features"])
    t1, t2, t3 = st.tabs(["Kestabilan & peringkat", "Performa vs jumlah fitur", "Ekstraksi (PCA)"])
    with t1:
        pal = C.PALETTES[MODE]
        d = rk.sort_values("frekuensi_terpilih_bootstrap")
        fig = go.Figure(go.Bar(x=d["frekuensi_terpilih_bootstrap"], y=d["label"], orientation="h",
                               marker_color=[pal["cls_m"] if f in sel else pal["cls_b"] for f in d["fitur"]]))
        fig.update_layout(title="Frekuensi terpilih (100 bootstrap L1) — merah muda = dipakai model", xaxis_title="Frekuensi")
        st.plotly_chart(C.style_fig(fig, MODE, height=720), width="stretch")
        st.dataframe(rk.drop(columns=["fitur"]).set_index("label").round(4), width="stretch")
    with t2:
        fs = C.read_csv("perbandingan_metode_seleksi_fitur.csv")
        m = st.radio("Metrik", ["roc_auc", "recall", "f2"], horizontal=True, format_func={"roc_auc": "ROC-AUC", "recall": "Recall (ganas)", "f2": "F2"}.get)
        fig = go.Figure()
        for i, meth in enumerate(fs["metode"].unique()):
            dd = fs[fs["metode"] == meth]
            fig.add_trace(go.Scatter(x=dd["k"], y=dd[m], mode="lines+markers", name=meth, error_y=dict(type="data", array=dd[m + "_sd"], visible=True),
                                     line=dict(color=C.PALETTES[MODE]["seq"][i])))
        fig.update_layout(title="Seleksi di dalam pipeline CV (tanpa kebocoran data)", xaxis_title="Jumlah fitur (k)", yaxis_title=m)
        st.plotly_chart(C.style_fig(fig, MODE, height=420, legend_bottom=True), width="stretch")
        st.markdown(f"**Fitur akhir ({len(sel)}):** " + ", ".join(lab[f] for f in cfg["features"]))
        st.caption("Aturan: k terkecil dengan ROC-AUC dan F2 (Logistic Regression, CV berulang) dalam toleransi 0,005 dan 0,01 dari model 30 fitur.")
    with t3:
        st.image(str(C.FIG / "10_pca_scree_loading.png"), caption="Scree plot dan loading PCA (data latih)")
        st.image(str(C.FIG / "11_penentuan_k_fitur.png"), caption="Penentuan jumlah fitur minimal")


def page_model(A, cfg):
    st.markdown("### Perbandingan model (nested cross-validation)")
    comp = C.read_csv("perbandingan_model_nestedcv.csv")
    metrics = [c for c in comp.columns if c not in ("Model", "Brier") and not c.endswith("(SD)")]
    m = st.selectbox("Metrik", metrics, index=metrics.index("F2") if "F2" in metrics else 0)
    d = comp.sort_values(m)
    fig = go.Figure(go.Bar(x=d[m], y=d["Model"], orientation="h", error_x=dict(type="data", array=d.get(m + " (SD)", None)),
                           marker_color=C.PALETTES[MODE]["accent"], hovertemplate="%{y}<br>%{x:.3f}<extra></extra>"))
    fig.update_layout(title=f"{m} (rata-rata ± SD pada 10 fold luar)", xaxis=dict(range=[max(0, d[m].min() - 0.08), min(1.0, d[m].max() + 0.04)]))
    st.plotly_chart(C.style_fig(fig, MODE, height=380), width="stretch")
    pretty = comp[["Model"]].copy()
    for c in metrics:
        pretty[c] = comp.apply(lambda r, c=c: f"{r[c]:.3f} ± {r[c + ' (SD)']:.3f}", axis=1)
    pretty["Brier"] = comp["Brier"].round(3)
    st.dataframe(pretty, hide_index=True, width="stretch")
    st.markdown(f'<div class="tml-pinkcard">Model F2 tertinggi: <b>{cfg["model_comparison_best_F2"]}</b>. Model final: <b>{cfg["model"]["nama"]}</b> '
                f'(paling mudah dijelaskan di antara kandidat dalam selisih F2 ≤ 0,01).</div>', unsafe_allow_html=True)
    st.markdown("#### Uji berpasangan terhadap model F2 tertinggi (corrected resampled t-test)")
    st.dataframe(C.read_csv("uji_berpasangan_model.csv").round(4), hide_index=True, width="stretch")
    st.caption("Fold saling tumpang tindih; baca p-value sebagai petunjuk, bukan bukti pasti.")
    st.image(str(C.FIG / "12_perbandingan_model_boxplot.png"), caption="Sebaran skor per fold luar")


def page_zona(A, cfg):
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve
    st.markdown("### Evaluasi pada set uji dan zona keputusan interaktif")
    p, y, te = C.test_probs()
    t0 = cfg["thresholds"]
    c1, c2, c3 = st.columns([1, 1, 0.6])
    tl = c1.slider("t_low (batas zona hijau)", 0.0, 0.5, float(round(t0["t_low"], 3)), 0.005)
    th = c2.slider("t_high (batas zona merah)", 0.5, 1.0, float(round(t0["t_high"], 3)), 0.005)
    c3.caption(f"Notebook: {t0['t_low']:.3f} · {t0['t_high']:.3f}")
    zone = np.where(p < tl, "hijau", np.where(p > th, "merah", "kuning"))
    nM, nB = int(y.sum()), int((1 - y).sum())
    miss = int(((zone == "hijau") & (y == 1)).sum())
    fpr = int(((zone == "merah") & (y == 0)).sum())
    k = st.columns(4)
    k[0].markdown(C.kpi("Ganas di zona hijau", f"{miss} / {nM}", "terlewat"), unsafe_allow_html=True)
    k[1].markdown(C.kpi("Jinak di zona merah", f"{fpr} / {int((zone == 'merah').sum())}", "ditandai ganas"), unsafe_allow_html=True)
    k[2].markdown(C.kpi("Zona kuning", f"{int((zone == 'kuning').sum())}", f"{100 * (zone == 'kuning').mean():.1f}% kasus"), unsafe_allow_html=True)
    k[3].markdown(C.kpi("Sensitivitas zona hijau", f"{100 * (nM - miss) / nM:.1f}%", f"n uji = {len(y)}"), unsafe_allow_html=True)
    ct = pd.crosstab(pd.Series(zone, name="zona").map(lambda z: f"{C.ZONE_ICON[z]} {z}"), pd.Series(np.where(y == 1, "Ganas", "Jinak"), name="diagnosis di data"))
    cc = _cc()
    h1, h2 = st.columns([1.3, 1])
    with h1:
        fig = go.Figure()
        bins = dict(start=0, end=1, size=0.04)
        fig.add_histogram(x=p[y == 0], xbins=bins, name="Jinak", marker_color=cc["Jinak"], opacity=.75)
        fig.add_histogram(x=p[y == 1], xbins=bins, name="Ganas", marker_color=cc["Ganas"], opacity=.75)
        fig.update_layout(barmode="overlay", title="Sebaran probabilitas ganas (set uji)", xaxis_title="Probabilitas ganas terkalibrasi", yaxis_title="Jumlah kasus")
        fig.add_vrect(x0=0, x1=tl, fillcolor=C.ZONE_COLOR["hijau"], opacity=.15, line_width=0)
        fig.add_vrect(x0=tl, x1=th, fillcolor=C.ZONE_COLOR["kuning"], opacity=.18, line_width=0)
        fig.add_vrect(x0=th, x1=1, fillcolor=C.ZONE_COLOR["merah"], opacity=.15, line_width=0)
        st.plotly_chart(C.style_fig(fig, MODE, height=360, legend_bottom=True), width="stretch")
    with h2:
        st.markdown("**Zona × diagnosis di data**")
        st.dataframe(ct, width="stretch")
        st.caption("Jumlah kasus uji kecil: interval kepercayaan lebar.")
    t1, t2, t3, t4 = st.tabs(["ROC", "Precision-Recall", "Kalibrasi", "Ambang tunggal"])
    with t1:
        f_, t_, th_ = roc_curve(y, p)
        fig = go.Figure(go.Scatter(x=f_, y=t_, mode="lines", name=f"ROC (AUC {roc_auc_score(y, p):.3f})", line=dict(color=C.PALETTES[MODE]["accent"], width=3)))
        fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line=dict(dash="dash", color="#999"))
        for name, thr, col in [("t_low", tl, C.ZONE_COLOR["hijau"]), ("t_high", th, C.ZONE_COLOR["merah"])]:
            pred = (p >= thr).astype(int)
            fig.add_trace(go.Scatter(x=[((pred == 1) & (y == 0)).sum() / nB], y=[((pred == 1) & (y == 1)).sum() / nM], mode="markers", name=f"ambang {name}",
                                     marker=dict(size=14, color=col, line=dict(width=2, color="#26364A"))))
        fig.update_layout(title="Kurva ROC (set uji)", xaxis_title="1 − spesifisitas", yaxis_title="Sensitivitas")
        st.plotly_chart(C.style_fig(fig, MODE, height=420, legend_bottom=True), width="stretch")
    with t2:
        pr, rc, _ = precision_recall_curve(y, p)
        fig = go.Figure(go.Scatter(x=rc, y=pr, mode="lines", name=f"PR-AUC {average_precision_score(y, p):.3f}", line=dict(color=C.PALETTES[MODE]["pink"], width=3)))
        fig.update_layout(title="Kurva Precision-Recall (set uji)", xaxis_title="Recall (ganas)", yaxis_title="Presisi", yaxis_range=[0, 1.02])
        st.plotly_chart(C.style_fig(fig, MODE, height=420), width="stretch")
    with t3:
        nb = st.slider("Jumlah bin", 3, 8, 5)
        fo, mp = calibration_curve(y, p, n_bins=nb, strategy="quantile")
        fig = go.Figure()
        fig.add_scatter(x=mp, y=fo, mode="lines+markers", name="model", line=dict(color=C.PALETTES[MODE]["cls_m"]))
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="kalibrasi sempurna", line=dict(dash="dash", color="#999"))
        fig.update_layout(title=f"Kurva kalibrasi (set uji) — Brier {brier_score_loss(y, p):.4f}", xaxis_title="Probabilitas diprediksi", yaxis_title="Proporsi ganas teramati")
        st.plotly_chart(C.style_fig(fig, MODE, height=420, legend_bottom=True), width="stretch")
        st.image(str(C.FIG / "14_kurva_kalibrasi.png"), caption="Kalibrasi pada data latih (out-of-fold) dan set uji dari notebook")
    with t4:
        thr = st.slider("Ambang tunggal", 0.0, 1.0, 0.5, 0.01)
        pred = (p >= thr).astype(int)
        tp, fn, fp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 0)).sum())
        rec, spe = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
        prec = tp / max(tp + fp, 1)
        f2 = 5 * prec * rec / max(4 * prec + rec, 1e-12)
        cm = np.array([[tn, fp], [fn, tp]])
        fig = px.imshow(cm, text_auto=True, x=["Prediksi jinak", "Prediksi ganas"], y=["Sebenarnya jinak", "Sebenarnya ganas"], color_continuous_scale=["#FFFFFF", "#8FB4E3"])
        fig.update_layout(coloraxis_showscale=False, title=f"Confusion matrix pada ambang {thr:.2f}")
        a, b = st.columns([1, 1])
        a.plotly_chart(C.style_fig(fig, MODE, height=320), width="stretch")
        b.dataframe(pd.DataFrame({"metrik": ["Recall (sensitivitas)", "Spesifisitas", "Presisi", "F2", "Akurasi"],
                                  "nilai": [rec, spe, prec, f2, (tp + tn) / len(y)]}).round(4), hide_index=True, width="stretch")


def page_interpretasi(A, cfg):
    st.markdown("### Interpretasi model")
    co = C.read_csv("koefisien_explainer_lr.csv").sort_values("koefisien_standar")
    pal = C.PALETTES[MODE]
    fig = go.Figure(go.Bar(x=co["koefisien_standar"], y=co["label"], orientation="h", marker_color=[pal["cls_m"] if v > 0 else pal["cls_b"] for v in co["koefisien_standar"]],
                           customdata=co["odds_ratio_per_1SD"], hovertemplate="%{y}<br>koef %{x:.3f}<br>OR %{customdata:.2f} per +1 SD<extra></extra>"))
    fig.update_layout(title="Koefisien Logistic Regression (fitur terstandardisasi)", xaxis_title="log-odds ganas per +1 SD")
    st.plotly_chart(C.style_fig(fig, MODE, height=340), width="stretch")
    st.markdown("#### Distribusi tiap fitur pada data referensi (data latih)")
    rp = C.read_csv("reference_percentiles.csv")
    f = st.selectbox("Fitur", rp["fitur"].unique(), format_func=lambda x: cfg["feature_labels"][x])
    d = rp[rp["fitur"] == f].set_index("kelas")
    fig = go.Figure()
    for name, col in _cc().items():
        r = d.loc[name]
        fig.add_trace(go.Box(name=name, q1=[r["P25"]], median=[r["P50"]], q3=[r["P75"]], lowerfence=[r["P5"]], upperfence=[r["P95"]], marker_color=col, boxpoints=False))
    fig.update_layout(title=f"{cfg['feature_labels'][f]}: P5–P95, kuartil, median", yaxis_title="nilai")
    st.plotly_chart(C.style_fig(fig, MODE, height=360), width="stretch")
    st.dataframe(d.drop(columns=["fitur", "label"]).round(4), width="stretch")
    st.markdown("#### Gambar dari notebook")
    c1, c2 = st.columns(2)
    c1.image(str(C.FIG / "18_permutation_importance.png"), caption="Permutation importance model final (set uji)")
    c2.image(str(C.FIG / "19_shap_summary.png"), caption="SHAP summary explainer Logistic Regression")
    st.image(str(C.FIG / "20_pohon_keputusan_dangkal.png"), caption="Decision Tree dangkal untuk penjelasan visual")
    st.markdown("#### Penanda Ide 3 (heuristik): evaluasi")
    st.dataframe(C.read_csv("evaluasi_penanda_ide3.csv").round(2), hide_index=True, width="stretch")
    st.caption("Kasus ganas di zona hijau sangat sedikit, sehingga kemampuan penanda ini tidak dapat disimpulkan dan tidak boleh diklaim sebagai peningkatan sensitivitas.")


def page_cluster(A, cfg):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.preprocessing import StandardScaler
    st.markdown("### Clustering tanpa label")
    d = C.get_dataset()
    feats = cfg["all_features"]
    Z = StandardScaler().fit_transform(d[feats])
    y = (d["diagnosis_kode"] == "M").astype(int).values
    k = st.slider("Jumlah klaster (K-Means)", 2, 8, 2)
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    P = PCA(2, random_state=42).fit_transform(Z)
    a, b, c = st.columns(3)
    a.markdown(C.kpi("Silhouette", f"{silhouette_score(Z, km.labels_):.3f}"), unsafe_allow_html=True)
    b.markdown(C.kpi("ARI vs diagnosis", f"{adjusted_rand_score(y, km.labels_):.3f}"), unsafe_allow_html=True)
    ct = pd.crosstab(pd.Series(km.labels_, name="klaster"), d["diagnosis"])
    c.markdown(C.kpi("Purity", f"{ct.max(axis=1).sum() / ct.values.sum():.3f}"), unsafe_allow_html=True)
    pal = C.PALETTES[MODE]
    c1, c2 = st.columns(2)
    f1 = px.scatter(x=P[:, 0], y=P[:, 1], color=d["diagnosis"], color_discrete_map=_cc(), opacity=.7, labels={"x": "PC1", "y": "PC2", "color": "Diagnosis"}, title="Label sebenarnya")
    f2 = px.scatter(x=P[:, 0], y=P[:, 1], color=km.labels_.astype(str), color_discrete_sequence=pal["seq"], opacity=.7, labels={"x": "PC1", "y": "PC2", "color": "Klaster"}, title=f"K-Means (k={k})")
    c1.plotly_chart(C.style_fig(f1, MODE, height=420, legend_bottom=True), width="stretch")
    c2.plotly_chart(C.style_fig(f2, MODE, height=420, legend_bottom=True), width="stretch")
    st.dataframe(ct, width="stretch")
    ev = C.read_csv("evaluasi_clustering.csv")
    fig = go.Figure()
    fig.add_scatter(x=ev["k"], y=ev["sil_KMeans"], name="Silhouette K-Means", mode="lines+markers")
    fig.add_scatter(x=ev["k"], y=ev["sil_Ward"], name="Silhouette Ward", mode="lines+markers")
    fig.add_scatter(x=ev["k"], y=ev["ARI_KMeans"], name="ARI K-Means", mode="lines+markers")
    fig.add_scatter(x=ev["k"], y=ev["ARI_GMM"], name="ARI GMM", mode="lines+markers")
    fig.update_layout(title="Evaluasi clustering dari notebook (seluruh data)", xaxis_title="k")
    st.plotly_chart(C.style_fig(fig, MODE, height=380, legend_bottom=True), width="stretch")


def page_metodologi(A, cfg):
    st.markdown("### Metodologi, log, dan berkas")
    st.markdown(
        "- **Pemisahan data:** 80% latih, 20% uji (stratified, seed 42), dilakukan sekali. Semua keputusan berbasis data memakai data latih saja.\n"
        "- **Tanpa kebocoran:** scaling dan seleksi fitur berada di dalam pipeline CV.\n"
        "- **Nested CV:** luar 5-fold × 2, dalam 3-fold, skor tuning F2.\n"
        "- **Kalibrasi:** dipilih dengan Brier score pada prediksi out-of-fold.\n"
        "- **Zona:** ambang dari probabilitas out-of-fold data latih dengan target ditetapkan di muka.\n"
        "- **Batasan:** dataset kecil dan retrospektif, tanpa validasi eksternal, tanpa grade atau stadium, tanpa data waktu.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Konfigurasi model (`config.json`)")
        st.json({k: cfg[k] for k in ["versi", "seed", "features", "model", "thresholds", "targets", "n_flag", "iso_threshold"]}, expanded=False)
    with c2:
        st.markdown("#### Unduh")
        d = C.get_dataset()
        st.download_button("⬇️ Dataset bersih (CSV)", d.to_csv(index=False).encode("utf-8"), file_name="dataset_bersih.csv", mime="text/csv")
        xlsx = C.ART / "dataset_bersih.xlsx"
        if xlsx.exists():
            st.download_button("⬇️ Dataset bersih (Excel)", xlsx.read_bytes(), file_name="dataset_bersih.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.download_button("⬇️ config.json", json.dumps(cfg, indent=2, ensure_ascii=False).encode("utf-8"), file_name="config.json", mime="application/json")
    st.markdown("#### Galeri gambar notebook")
    figs = sorted(p.name for p in C.FIG.glob("*.png"))
    pick = st.selectbox("Pilih gambar", figs)
    st.image(str(C.FIG / pick))


def render():
    try:
        A = C.get_artifacts()
    except Exception as e:  # noqa: BLE001
        C.show_error_missing_artifacts(e)
        return
    cfg = A["cfg"]
    page = st.pills("Menu", PAGES, default=PAGES[0], key="page_statistik", label_visibility="collapsed") or PAGES[0]
    fn = {PAGES[0]: page_ringkasan, PAGES[1]: page_eda, PAGES[2]: page_uji, PAGES[3]: page_seleksi, PAGES[4]: page_model,
          PAGES[5]: page_zona, PAGES[6]: page_interpretasi, PAGES[7]: page_cluster, PAGES[8]: page_metodologi}[page]
    fn(A, cfg)
    C.disclaimer_box()
