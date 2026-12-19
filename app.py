import joblib
import pandas as pd
import streamlit as st

# Konfigurasi halaman (harus menjadi perintah Streamlit pertama)
st.set_page_config(
    page_title="Prediksi Biaya Asuransi Medis",
    page_icon="🏥",
    layout="centered",
)

# Konstanta aplikasi
MODEL_PATH = "model_insurance_pipeline.pkl"
FITUR = ["age", "bmi", "children", "sex", "smoker", "region"]
RENTANG_LATIH = {
    "age": (18, 64),
    "bmi": (15.96, 53.13),
    "children": (0, 5),
}
RATA_RATA_CHARGES = 13270.42  # Rata-rata biaya pada dataset insurance.csv

@st.cache_resource
def muat_model(path):
    """Memuat model pipeline sekali saja dan menyimpannya di cache."""
    return joblib.load(path)

# Memuat model dengan penanganan error
try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan app.py."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# Sidebar: Informasi singkat model
with st.sidebar:
    st.header("ℹ️ Informasi Model")
    st.markdown(
        """
        - **Algoritma:** Multiple Linear Regression (`Pipeline` dengan `StandardScaler` & `OneHotEncoder`)
        - **Dataset:** `insurance.csv` (1.338 baris, 6 fitur input)
        - **Target:** `charges` (biaya asuransi medis dalam USD)
        """
    )
    st.divider()
    st.subheader("Metrik Evaluasi (Data Uji 20%)")
    st.write("- **MAE:** `$4,181.19`")
    st.write("- **RMSE:** `$5,796.28`")
    st.write("- **R² Score:** `0.7836`")

# Tampilan utama
st.title("🏥 Prediksi Biaya Asuransi Medis")
st.write(
    "Masukkan data profil nasabah di bawah ini untuk memperkirakan "
    "biaya asuransi medis tahunan (`charges`)."
)

# Input pengguna (3 numerik + 3 kategorikal = 6 input)
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Usia (age)", min_value=0, max_value=100, value=30, step=1)
    bmi = st.number_input("Indeks Massa Tubuh (bmi)", min_value=10.0, max_value=70.0, value=28.5, step=0.1)
    children = st.number_input("Jumlah Anak/Tanggungan (children)", min_value=0, max_value=10, value=1, step=1)

with col2:
    sex = st.selectbox("Jenis Kelamin (sex)", options=["male", "female"])
    smoker = st.radio("Status Perokok (smoker)", options=["no", "yes"], horizontal=True)
    region = st.selectbox(
        "Wilayah Tempat Tinggal (region)",
        options=["southeast", "southwest", "northwest", "northeast"],
    )

# Tombol prediksi
if st.button("Prediksi Biaya Asuransi", type="primary"):
    nilai_num = {"age": age, "bmi": bmi, "children": children}

    # Validasi input: usia minimal & peringatan di luar rentang data latih
    if age < 18:
        st.error("Usia tidak valid untuk polis mandiri. Masukkan usia minimal 18 tahun.")
    else:
        luar = [
            f for f, (bawah, atas) in RENTANG_LATIH.items()
            if not bawah <= nilai_num[f] <= atas
        ]
        if luar:
            st.warning(
                "Nilai " + ", ".join(luar) + " berada di luar rentang data latih "
                "(age: 18–64; bmi: 15.96–53.13; children: 0–5). "
                "Prediksi mungkin kurang reliable (ekstrapolasi)."
            )

        # Inferensi dengan penanganan error
        try:
            data_input = pd.DataFrame([{
                "age": age,
                "bmi": bmi,
                "children": children,
                "sex": sex,
                "smoker": smoker,
                "region": region,
            }], columns=FITUR)
            hasil = float(model.predict(data_input)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            hasil = max(hasil, 0.0)  # Pastikan biaya tidak bernilai negatif
            st.subheader("Hasil Prediksi")
            st.metric(
                label="Estimasi Biaya Asuransi Tahunan",
                value=f"${hasil:,.2f}",
                delta=f"{hasil - RATA_RATA_CHARGES:+,.2f} vs rata-rata dataset",
                delta_color="inverse",
            )

            if smoker == "yes":
                st.warning("Catatan: Status perokok (`smoker = yes`) memberikan kontribusi kenaikan biaya asuransi yang signifikan.")
            else:
                st.success("Status non-perokok (`smoker = no`) cenderung menghasilkan estimasi biaya yang lebih rendah.")

            # Visualisasi perbandingan terhadap rata-rata dataset
            st.subheader("Perbandingan Estimasi vs Rata-Rata Dataset")
            grafik = pd.DataFrame(
                {"Biaya (USD)": [RATA_RATA_CHARGES, hasil]},
                index=["Rata-rata Dataset", "Prediksi Anda"],
            )
            st.bar_chart(grafik)
            st.caption(
                "Hasil merupakan estimasi model regresi berdasarkan pola pada dataset "
                "insurance.csv, bukan penawaran premi resmi."
            )