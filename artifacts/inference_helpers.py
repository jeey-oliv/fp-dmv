# inference_helpers.py — dibuat otomatis oleh notebook. Dipakai oleh dashboard Streamlit.
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.neighbors import NearestNeighbors


def load_artifacts(art_dir="artifacts"):
    d = Path(art_dir)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    model = joblib.load(d / "model_final.joblib")
    explainer = joblib.load(d / "explainer_lr.joblib")
    iso = joblib.load(d / "isoforest.joblib")
    ref = pd.read_csv(d / "reference_cases.csv")
    feats = cfg["features"]
    scaler = explainer.named_steps["scaler"]
    nn = NearestNeighbors(n_neighbors=5).fit(scaler.transform(ref[feats]))
    ben = ref[ref["y"] == 0][feats]
    mal = ref[ref["y"] == 1][feats]
    return {"cfg": cfg, "features": feats, "model": model, "explainer": explainer, "iso": iso, "ref": ref,
            "nn": nn, "ref_benign": ben, "ref_malignant": mal, "benign_p90": ben.quantile(0.90)}


def make_row(A, values):
    feats = A["features"]
    missing = [f for f in feats if f not in values]
    if missing:
        raise ValueError("Fitur belum diisi: " + ", ".join(missing))
    return pd.DataFrame([{f: float(values[f]) for f in feats}])[feats]


def predict_prob(A, X):
    return float(A["model"].predict_proba(X)[0, 1])


def assign_zone(A, p):
    t = A["cfg"]["thresholds"]
    if p < t["t_low"]:
        return "hijau"
    if p > t["t_high"]:
        return "merah"
    return "kuning"


def fmt_pct(p):
    if p < 0.01:
        return "<1%"
    if p > 0.99:
        return ">99%"
    return f"{p * 100:.0f}%"


def contributions(A, X):
    sc = A["explainer"].named_steps["scaler"]
    clf = A["explainer"].named_steps["clf"]
    z = sc.transform(X)[0]
    return pd.Series(z * clf.coef_[0], index=A["features"]).sort_values(ascending=False)


def explain_sentence(A, X, p, zone):
    lab = A["cfg"]["feature_labels"]
    thr = A["cfg"]["min_contrib"]
    c = contributions(A, X)
    up = [lab[f] for f, v in c.items() if v > thr][:3]
    down = [lab[f] for f, v in c.sort_values().items() if v < -thr][:2]
    if zone == "hijau":
        s = f"Estimasi model menunjukkan kecenderungan tumor jinak (probabilitas ganas {fmt_pct(p)})."
    elif zone == "merah":
        s = (f"Estimasi model menunjukkan kecenderungan tumor ganas (probabilitas {fmt_pct(p)}). "
             "Disarankan evaluasi lanjutan sesuai prosedur klinis.")
    else:
        s = (f"Estimasi model tidak cukup pasti (probabilitas ganas {fmt_pct(p)}). "
             "Disarankan evaluasi lanjutan sesuai prosedur klinis.")
    t_up = " Pengukuran yang paling mendorong ke arah ganas: " + ", ".join(up) + "." if up else ""
    t_down = " Pengukuran yang paling menahan ke arah ganas: " + ", ".join(down) + "." if down else ""
    if zone == "hijau":
        t_up = (" Pengukuran yang relatif mendekati pola ganas (belum cukup untuk mengubah zona): " + ", ".join(up) + ".") if up else ""
        s += t_down + t_up
    else:
        s += t_up + t_down
    return s


def percentile_profile(A, X):
    ben, mal, lab = A["ref_benign"], A["ref_malignant"], A["cfg"]["feature_labels"]
    rows = []
    for f in A["features"]:
        v = float(X[f].iloc[0])
        rows.append({"fitur": f, "label": lab[f], "nilai": v,
                     "persentil_vs_jinak": 100 * float((ben[f] <= v).mean()),
                     "persentil_vs_ganas": 100 * float((mal[f] <= v).mean())})
    return pd.DataFrame(rows)


def flag_menonjol(A, X, zone):
    p90 = A["benign_p90"]
    above = [f for f in A["features"] if float(X[f].iloc[0]) > float(p90[f])]
    flagged = (zone == "hijau") and (len(above) >= A["cfg"]["n_flag"])
    return flagged, above


def similar_cases(A, X, k=5):
    Z = A["explainer"].named_steps["scaler"].transform(X)
    dist, idx = A["nn"].kneighbors(Z, n_neighbors=k)
    out = A["ref"].iloc[idx[0]][["id", "Diagnosis"]].copy()
    out["jarak"] = dist[0]
    return out.reset_index(drop=True)


def check_input(A, X):
    warns = []
    lab = A["cfg"]["feature_labels"]
    ranges = A["cfg"]["valid_ranges"]
    for f in A["features"]:
        lo, hi = ranges[f]
        slack = 0.1 * (hi - lo)
        v = float(X[f].iloc[0])
        if v < lo - slack or v > hi + slack:
            warns.append(f"Nilai {lab[f]} = {v:g} berada di luar rentang wajar data referensi ({lo:g}–{hi:g}); periksa satuan dan desimal.")
    if float(A["iso"].decision_function(X)[0]) < A["cfg"]["iso_threshold"]:
        warns.append("Kombinasi pengukuran tidak lazim dibanding data referensi; hasil model kurang dapat diandalkan.")
    return warns


def analyze_case(A, values):
    X = make_row(A, values)
    p = predict_prob(A, X)
    zone = assign_zone(A, p)
    flagged, above = flag_menonjol(A, X, zone)
    lab = A["cfg"]["feature_labels"]
    return {"p": p, "zone": zone, "zone_text": A["cfg"]["zone_text"][zone], "sentence": explain_sentence(A, X, p, zone),
            "contributions": contributions(A, X), "percentiles": percentile_profile(A, X),
            "flag_menonjol": flagged, "fitur_menonjol": [lab[f] for f in above],
            "similar": similar_cases(A, X), "warnings": check_input(A, X), "disclaimer": A["cfg"]["disclaimer"]}
