# Prediksi Kadar Gas CO di Udara

Proyek UAS Big Data dan Machine Learning.

## Deskripsi
Aplikasi Streamlit untuk memprediksi kadar gas karbon monoksida (CO, mg/m3) dari pembacaan sensor gas murah,
kondisi cuaca, dan waktu pengukuran. Dataset: Air Quality UCI (9.357 data per jam, Maret 2004 sampai April 2005).

## Metode
- Jenis: Regresi
- Target: CO(GT)
- Model: Random Forest
- MAE: 0.246 | RMSE: 0.378 | R2: 0.927

## Isi repository
- app.py : aplikasi Streamlit
- model.pkl : model yang sudah dilatih di Google Colab
- info_model.json : daftar fitur, rentang nilai, dan hasil evaluasi
- requirements.txt : daftar library

## Menjalankan di komputer sendiri
pip install -r requirements.txt
streamlit run app.py
