# TUMOLYTICS — Tumor Data Intelligence
*Transforming Data into Understanding.*

Dashboard Streamlit tiga mode berbasis dataset Breast Cancer Wisconsin (Diagnostic):

| Mode | Untuk | Isi |
|---|---|---|
| 📊 Statistik | peneliti | EDA interaktif, uji statistik, seleksi fitur, perbandingan model, evaluasi dan slider zona, interpretasi, clustering, metodologi |
| 🩺 Dokter | tenaga medis | Periksa kasus (zona 🟢🟡🔴, alasan, persentil, kasus serupa), peta kasus, unggah banyak kasus, riwayat sesi, ringkasan unduhan |
| 🎀 Edukasi | masyarakat | kartu balik, alur pemeriksaan, kuis mitos/fakta, jelajah sel (tanpa prediksi individual) |

> Proyek akademik berbasis data publik. Hasil bukan diagnosis dan tidak menggantikan pemeriksaan tenaga medis.

## Struktur
```
app.py                 # pintu masuk + pemilih mode
modes/                 # common.py, statistik.py, dokter.py, edukasi.py
artifacts/             # keluaran notebook (model, config.json, tabel, gambar, inference_helpers.py)
.streamlit/config.toml # tema dasar
requirements.txt
```

## PENTING sebelum deploy
1. Ganti isi folder `artifacts/` dengan **zip dari notebook Colab-mu sendiri** (`artifacts_streamlit.zip` → ekstrak ke `artifacts/`).
2. Samakan versi pustaka: buka `artifacts/requirements.txt` (versi tempat model dilatih) dan salin baris `numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib` ke `requirements.txt` di folder utama. Model `joblib` hanya aman dimuat dengan versi scikit-learn yang sama.
3. Jalankan lokal untuk mencoba: `pip install -r requirements.txt` lalu `streamlit run app.py`.

## Deploy (Streamlit Community Cloud)
1. Unggah seluruh folder ini ke repositori GitHub (pastikan `artifacts/` ikut, termasuk `*.joblib`).
2. Di share.streamlit.io: *New app* → pilih repositori, branch, dan `app.py` sebagai berkas utama.
3. Salin tautan aplikasi ke berkas txt dan PPT pengumpulan.

Tautan langsung ke mode tertentu: `?mode=statistik`, `?mode=dokter`, `?mode=edukasi`.
