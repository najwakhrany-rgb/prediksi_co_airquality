
import json
import joblib
import pandas as pd
import streamlit as st

# ---------- Pengaturan halaman ----------
st.set_page_config(page_title="Prediksi Kadar CO", page_icon="🌫️", layout="centered")


# ---------- Memuat model dan informasi (hanya sekali) ----------
@st.cache_resource
def muat_model():
    return joblib.load("model.pkl")


@st.cache_data
def muat_info():
    with open("info_model.json", encoding="utf-8") as f:
        return json.load(f)


model = muat_model()
info = muat_info()
FITUR = info["fitur"]          # urutan fitur sama persis dengan saat training di Colab
RENTANG = info["rentang"]      # nilai min, max, dan median setiap fitur

# ---------- Judul dan deskripsi ----------
st.title("🌫️ Prediksi Kadar Gas CO di Udara")
st.write(
    "Aplikasi ini memperkirakan **kadar gas karbon monoksida (CO)** dalam satuan mg/m³ "
    "dari pembacaan sensor gas murah, kondisi cuaca, dan waktu pengukuran."
)

with st.expander("Tentang dataset"):
    st.write(
        "Dataset **Air Quality UCI** berisi data per jam dari sensor kualitas udara di sebuah kota di Italia "
        "(Maret 2004 sampai April 2005). Kadar CO sebenarnya diukur oleh alat resmi, "
        "lalu model machine learning mempelajari hubungannya dengan pembacaan sensor murah, cuaca, dan waktu."
    )
    st.write(f"Jumlah data yang dipakai untuk belajar dan menguji model: **{info['jumlah_data']:,}** baris.")

st.divider()

# ---------- Input ----------
st.subheader("1. Masukkan data")
st.caption("Nilai awal adalah nilai tengah (median) dari dataset. Ubah sesuai kondisi yang ingin diprediksi.")

masukan = {}

st.markdown("**Pembacaan sensor** (satuan sesuai dataset)")
kol1, kol2 = st.columns(2)
sensor = [
    ("PT08.S1(CO)", "Sensor 1 (CO)"),
    ("PT08.S2(NMHC)", "Sensor 2 (NMHC)"),
    ("PT08.S3(NOx)", "Sensor 3 (NOx)"),
    ("PT08.S4(NO2)", "Sensor 4 (NO2)"),
    ("PT08.S5(O3)", "Sensor 5 (O3)"),
]
for i, (kolom, label) in enumerate(sensor):
    r = RENTANG[kolom]
    with (kol1 if i % 2 == 0 else kol2):
        masukan[kolom] = st.number_input(
            label, min_value=float(r["min"]), max_value=float(r["max"]),
            value=float(r["median"]), key=kolom,
            help=f"Rentang di dataset: {r['min']} sampai {r['max']}",
        )

st.markdown("**Kondisi cuaca**")
kol3, kol4, kol5 = st.columns(3)
cuaca = [
    ("T", "Suhu (°C)", kol3),
    ("RH", "Kelembapan relatif (%)", kol4),
    ("AH", "Kelembapan absolut", kol5),
]
for kolom, label, kol in cuaca:
    r = RENTANG[kolom]
    with kol:
        masukan[kolom] = st.number_input(
            label, min_value=float(r["min"]), max_value=float(r["max"]),
            value=float(r["median"]), key=kolom,
            help=f"Rentang di dataset: {r['min']} sampai {r['max']}",
        )

st.markdown("**Waktu pengukuran**")
kol6, kol7 = st.columns(2)
with kol6:
    masukan["Jam"] = st.slider("Jam (0 sampai 23)", 0, 23, 12)
with kol7:
    pilihan_hari = st.selectbox("Jenis hari", ["Hari kerja (Senin-Jumat)", "Akhir pekan (Sabtu-Minggu)"])
    masukan["Akhir_Pekan"] = 1 if pilihan_hari.startswith("Akhir") else 0

st.divider()

# ---------- Prediksi ----------
st.subheader("2. Hasil prediksi")

if st.button("Prediksi kadar CO", type="primary"):
    data_input = pd.DataFrame([masukan])[FITUR]       # urutan kolom disamakan dengan model
    hasil = float(model.predict(data_input)[0])

    st.metric("Perkiraan kadar CO", f"{hasil:.2f} mg/m³")
    st.write(
        f"Sebagai pembanding, rata-rata kadar CO pada dataset adalah **{info['rata_rata_co']:.2f} mg/m³**."
    )
    st.caption("Ini perkiraan dari model, bukan hasil pengukuran alat resmi.")
else:
    st.info("Isi data di atas, lalu klik tombol **Prediksi kadar CO**.")

st.divider()

# ---------- Informasi model ----------
st.subheader("3. Informasi model")
st.write(f"**Metode:** Regresi  |  **Model:** {info['nama_model']}")

m1, m2, m3 = st.columns(3)
m1.metric("MAE", f"{info['mae']:.3f}")
m2.metric("RMSE", f"{info['rmse']:.3f}")
m3.metric("R²", f"{info['r2']:.3f}")

st.caption(
    "MAE dan RMSE makin kecil makin baik (satuan mg/m³). R² makin dekat 1 makin baik. "
    f"Jika diuji dengan pembagian berdasarkan urutan waktu, R² model adalah {info['r2_waktu']:.3f}."
)
