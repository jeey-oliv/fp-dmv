# Artefak untuk dashboard Streamlit

Dibuat otomatis oleh notebook pada 2026-12-10 09:30 (Python 3.12.3, scikit-learn 1.9.1).

- `model_final.joblib`, `explainer_lr.joblib`, `isoforest.joblib`: model (WAJIB memakai versi scikit-learn yang sama; lihat requirements.txt)
- `config.json`: fitur, label tampilan, ambang zona (t_low=0.0622, t_high=0.8905), rentang valid, metrik, teks zona, disclaimer
- `reference_cases.csv`: data latih terpilih untuk persentil dan kasus serupa
- `inference_helpers.py`: `load_artifacts()` dan `analyze_case()` — panggil dari Streamlit
- `contoh_kasus.csv`: tiga contoh kasus (jinak jelas, tidak pasti, ganas jelas) untuk tombol contoh di dashboard
- `*.csv` lain dan `figures/*.png`: bahan halaman Peneliti dan Edukasi
- `dataset_bersih.xlsx` / `.csv`: dataset bersih

Catatan: dashboard ini proyek akademik; hasilnya bukan diagnosis.
