# Analisis dan Prediksi Popularitas Destinasi Wisata di Bali Tahun 2022 Menggunakan Machine Learning

Proyek **Kelompok 10** yang mengklasifikasikan destinasi wisata di Bali menjadi **Ramai** atau **Kurang Ramai** dengan lima model *machine learning*: `Logistic Regression`, `K-Nearest Neighbors`, `SVM (RBF)`, `Random Forest`, dan `Gradient Boosting`.

**Anggota Kelompok 10:**
* Rizqi Hidayat (2310512015)
* Laura Jesika Angelina (2410511015)
* Akhbar Wahyu Andika (2410512023)
* Febriyan (2410513008)

**Dosen Pengampu:** Dr. Nadifa Sofia, S. Kom., M.Kom.

---

## Latar Belakang & Tujuan

Kunjungan wisata di Bali tidak tersebar merata: sebagian kecil destinasi menyerap sebagian besar pengunjung. Karena data kunjungan resmi per objek sulit diperoleh, **jumlah ulasan Google Maps** dipakai sebagai *proxy* tingkat keramaian.

1. Menjelaskan karakteristik destinasi populer (rating, jumlah ulasan, lokasi, harga tiket) melalui EDA.
2. Membangun model klasifikasi destinasi ramai dan kurang ramai.
3. Membandingkan lima model secara adil dengan *cross-validation*.
4. Mengidentifikasi fitur paling berpengaruh dan memprediksi destinasi baru.

---

## Dataset

**Sumber:** *Bali Popular Destination for Tourist 2022* (data sekunder dari Google Maps), berisi **34 destinasi** dan **8 kolom asli**: `Place`, `Location`, `Coordinate`, `Google Maps Rating`, `Google Reviews (Count)`, `Source`, `Description`, `Tourism/Visitor Fee`.

**Target:** destinasi berlabel *Ramai* jika jumlah ulasannya di atas median (**9.345,5 ulasan**). Kedua kelas seimbang, masing-masing 17 destinasi.

---

## Metodologi

1. **Pra-pemrosesan**
   * Koordinat (format desimal dan derajat-menit-detik) diubah menjadi `Latitude` dan `Longitude` desimal.
   * Biaya tiket dibaca manual dari teks asli menjadi tiket minimum dan maksimum (USD), lalu dirata-ratakan. Kurs sekitar Rp15.700/USD.
   * Lima destinasi tanpa harga tiket yang jelas diimputasi median di dalam *pipeline*.
2. **Rekayasa fitur**
   * `Jarak_Kuta_km` dan `Jarak_Ubud_km` (rumus Haversine).
   * `Tiket_Tersedia` sebagai penanda ada atau tidaknya data tiket.
3. **EDA**
   * Jumlah ulasan sangat miring ke kanan, sedangkan rating terkumpul di kisaran 4,2–4,8.
   * Transformasi `log(1+x)` mengubah *skewness* ulasan dari 2,14 menjadi sekitar -1,04.
4. **Pemodelan**
   * *Pipeline*: imputasi median → standarisasi → model.
   * *Baseline* menebak kelas mayoritas.
   * *Hyperparameter* dibuat konservatif tanpa *tuning*, karena percobaan awal dengan *nested CV* justru menurunkan akurasi.
5. **Evaluasi**
   * *Repeated Stratified 5-Fold Cross-Validation* (10 ulangan, 50 pengujian).
   * *Leave-One-Out Cross-Validation* (LOOCV).

---

## Hasil Utama

### 1. Perbandingan Model

| Model | Akurasi | Std. Akurasi | Precision | Recall | F1 | ROC-AUC | Akurasi LOOCV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (mayoritas) | 0,443 | 0,029 | 0,171 | 0,400 | 0,240 | 0,500 | – |
| Logistic Regression | 0,625 | 0,175 | 0,619 | 0,680 | 0,623 | 0,742 | 0,588 |
| K-Nearest Neighbors | 0,563 | 0,180 | 0,556 | 0,740 | 0,620 | 0,664 | 0,588 |
| SVM (RBF) | 0,590 | 0,185 | 0,587 | 0,660 | 0,592 | 0,627 | 0,500 |
| Random Forest | 0,566 | 0,185 | 0,571 | 0,683 | 0,599 | 0,633 | 0,588 |
| **Gradient Boosting** | **0,716** | **0,173** | **0,729** | **0,732** | **0,706** | **0,804** | **0,676** |

**Gradient Boosting** adalah model terbaik berdasarkan ROC-AUC.

### 2. Faktor Paling Berpengaruh (*Permutation Importance*, Gradient Boosting)

| Fitur | Penurunan akurasi saat diacak |
| :--- | :---: |
| `Jarak_Kuta_km` | 0,414 |
| `Latitude` | 0,164 |
| `Tiket_Tersedia` | 0,163 |

Fitur lainnya (`Longitude`, `Jarak_Ubud_km`, `Tiket_USD`, `Rating`) bernilai 0,000.

### 3. Prediksi

Dataset tidak memiliki dimensi waktu, sehingga *forecasting* deret waktu tidak dilakukan. Prediksi berupa **kelas keramaian**, baik untuk destinasi yang sudah ada (*out-of-fold*) maupun destinasi baru melalui fungsi `prediksi_destinasi()`.

---

## Keterbatasan

* Data sangat kecil (34 baris) dan simpangan *cross-validation* besar, sehingga selisih antar model bisa berada dalam batas *noise*.
* Jumlah ulasan bukan jumlah pengunjung sebenarnya.
* Seluruh destinasi ramai memiliki data tiket. Pengaruh `Tiket_Tersedia` kemungkinan mencerminkan cara data dikumpulkan, bukan penyebab keramaian.

## Pengembangan Selanjutnya

* Menambah jumlah destinasi dan memakai data kunjungan resmi atau musiman.
* Menambah fitur: kategori destinasi, akses jalan, waktu tempuh, fasilitas, dan rating platform lain.
* Melakukan *tuning* dengan *nested CV* dan validasi spasial.
* Memakai SHAP atau *partial dependence* untuk interpretasi.
* Menstandarkan sumber harga tiket.

---

## Cara Menjalankan

1. Buka berkas *notebook* (`.ipynb`) proyek ini di Google Colab.
2. Unggah dataset *Bali Popular Destination for Tourist 2022*.
3. Jalankan seluruh sel secara berurutan.
