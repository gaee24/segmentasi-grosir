# Segmentasi Pelanggan Grosir (CRISP-DM)

Aplikasi Streamlit: EDA, transformasi Box-Cox, K-Means / Ward / GMM, profiling klaster, dan prediksi pelanggan baru.

## Jalankan lokal
    pip install -r requirements.txt
    streamlit run app.py
    uvicorn api:app --reload      # opsional: REST API (docs di /docs)

## Deploy ke Streamlit Cloud
1. Unggah seluruh isi folder ini ke repo GitHub.
2. Di share.streamlit.io pilih repo, branch, dan file utama `app.py`.

Ubah nama penyusun, NIM, dan mata kuliah di bagian `EDIT BAGIAN INI` pada `views.py`.
