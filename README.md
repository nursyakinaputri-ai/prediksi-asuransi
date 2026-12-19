<<<<<<< HEAD
# Prediksi Biaya Asuransi Medis

Aplikasi web interaktif berbasis **Streamlit** untuk memprediksi biaya asuransi medis tahunan (`charges`) menggunakan model **Multiple Linear Regression** yang telah di-deploy sebagai pipeline.

## Deskripsi Proyek
Aplikasi ini merupakan bagian dari Tugas Praktikum Modul 10 Data Mining. Model dilatih menggunakan dataset `insurance.csv` (1.338 baris, 6 fitur input) untuk memperkirakan biaya asuransi medis nasabah berdasarkan usia, BMI, jumlah tanggungan, jenis kelamin, status perokok, dan wilayah tempat tinggal.

## Keterangan Model
- **Algoritma:** Multiple Linear Regression (`Pipeline` dengan `StandardScaler` untuk fitur numerik dan `OneHotEncoder` untuk fitur kategorikal)
- **Dataset:** `insurance.csv` (1.338 baris, 6 fitur: `age`, `bmi`, `children`, `sex`, `smoker`, `region`; target: `charges`)
- **Evaluasi Data Uji (20%):**
  - **MAE:** `$4,181.19`
  - **RMSE:** `$5,796.28`
  - **R² Score:** `0.7836`

## Cara Menjalankan Secara Lokal
1. Install dependensi:
   ```bash
   pip install -r requirements.txt
