# Klasifikasi Medical Condition dengan CRISP-DM

Penerapan kerangka CRISP-DM pada [Healthcare Dataset (Kaggle)](https://www.kaggle.com/datasets/prasad22/healthcare-dataset).

## Struktur
- `crisp_dm_healthcare.py` : pipeline lengkap (Fase 1-6), menghasilkan `output_healthcare/`
- `app.py`                 : aplikasi Streamlit (laporan interaktif + form prediksi)
- `output_healthcare/`     : grafik, tabel, dan model hasil training

## Menjalankan lokal
```bash
pip install -r requirements-dev.txt
python crisp_dm_healthcare.py      # butuh healthcare_dataset.csv
streamlit run app.py
```

## Deploy
Streamlit Community Cloud -> New app -> pilih repo ini -> Main file: `app.py`.

> Catatan: data bersifat sintetis; model tidak untuk keputusan klinis.
