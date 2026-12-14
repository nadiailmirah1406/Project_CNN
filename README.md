# Klasifikasi Ekspresi Wajah sebagai Indikator Awal Tingkat Kepuasan Pelanggan Restoran Menggunakan Convolutional Neural Network (CNN)

Proyek ini membangun model *Deep Learning* berbasis **Convolutional Neural Network (CNN)** untuk mengklasifikasikan ekspresi wajah manusia menjadi tiga tingkat kepuasan pelanggan restoran (**Puas**, **Netral**, dan **Tidak Puas**).

## Deskripsi Proyek
Evaluasi kepuasan pelanggan di restoran umumnya masih mengandalkan survei manual yang sering diabaikan. Dengan memanfaatkan *computer vision*, sistem ini mendeteksi ekspresi wajah pengunjung dan memetakannya ke dalam indikator kepuasan pelanggan secara otomatis, mulai dari persiapan data hingga pengujian pada gambar wajah baru menggunakan deteksi wajah Haar Cascade.

## Dataset & Pemetaan Kelas
Proyek ini menggunakan dataset **FER-2013** (`msambare/fer2013` dari Kaggle) yang dikelompokkan ulang dari 7 kategori ekspresi asli menjadi **3 kelas kepuasan**:

| Kelas Kepuasan | Kategori Asli FER-2013 | Data Training (80%) | Data Validasi (20%) | Data Testing |
| :--- | :--- | :---: | :---: | :---: |
| **Puas** | `happy` | 5.772 | 1.443 | 1.774 |
| **Netral** | `neutral` | 3.972 | 993 | 1.233 |
| **Tidak Puas** | `angry`, `disgust`, `sad` | 7.409 | 1.852 | 2.316 |
| **Total** | | **17.153** | **4.288** | **5.323** |

*(Catatan: Kategori `fear` dan `surprise` tidak disertakan dalam pemetaan kepuasan pelanggan).*

## Arsitektur Model CNN
Model dibangun menggunakan `TensorFlow / Keras` (`Sequential`) dengan parameter input gambar *grayscale* berukuran **48 × 48 piksel** (`total parameter: 683.011`):
- **Blok Konvolusi 1:** `Conv2D(32, (3,3), ReLU)` + `MaxPooling2D((2,2))`
- **Blok Konvolusi 2:** `Conv2D(64, (3,3), ReLU)` + `MaxPooling2D((2,2))`
- **Blok Konvolusi 3:** `Conv2D(128, (3,3), ReLU)` + `MaxPooling2D((2,2))`
- **Klasifikasi:** `Flatten()` -> `Dense(128, ReLU)` -> `Dropout(0.5)` -> `Dense(3, Softmax)`
- **Konfigurasi Training:** Optimizer `Adam` (`lr=0.001`), Loss `sparse_categorical_crossentropy`, `Batch Size = 64`, dilengkapi *callback* `EarlyStopping`, `ModelCheckpoint`, dan `ReduceLROnPlateau`.

## Hasil Evaluasi Model
Pelatihan berjalan hingga epoch ke-18 (*early stopping*) dengan bobot terbaik pada **epoch ke-6**. Berikut adalah performa model pada **5.323 data testing**:

- **Test Accuracy:** **70.81%** (Validation Accuracy terbaik: **72.08%**)
- **Test Loss:** **0.6681**

### Performa per Kelas (*Classification Report*)

| Kategori | Precision | Recall | F1-Score | Jumlah Data |
| :--- | :---: | :---: | :---: | :---: |
| **Puas** | 79.81% | 80.44% | **80.12%** | 1.774 |
| **Netral** | 60.87% | 42.01% | **49.71%** | 1.233 |
| **Tidak Puas** | 67.96% | 78.76% | **72.96%** | 2.316 |

## Alur Pengerjaan dalam Notebook
1. **Tahap 1 - 2:** Instalasi `kagglehub`, konfigurasi *random seed* (`42`), pengecekan GPU, dan eksplorasi distribusi dataset FER-2013.
2. **Tahap 3 - 4:** Pemetaan 7 ekspresi menjadi 3 kelas (`puas`, `netral`, `tidak_puas`), *resizing* (48×48 *grayscale*), normalisasi piksel (`0–1`), dan optimasi pipeline (`AUTOTUNE`).
3. **Tahap 5 - 7:** Pembangunan arsitektur CNN, kompilasi, pelatihan model dengan *callbacks*, serta visualisasi grafik *Accuracy* dan *Loss*.
4. **Tahap 8 - 10:** Evaluasi pada *test set*, pembuatan *Confusion Matrix*, analisis *Classification Report*, dan penyimpanan model terbaik (`model_kepuasan_3kelas.keras`).
5. **Tahap 11:** Pengujian model pada foto wajah baru menggunakan deteksi wajah **OpenCV Haar Cascade** (`haarcascade_frontalface_default.xml`) dan visualisasi probabilitas prediksi.

## Teknologi & Library
- **Python 3** (Google Colab GPU T4)
- `TensorFlow` & `Keras` (v2.21.0)
- `OpenCV (cv2)` & `Pillow`
- `NumPy` & `Pandas`
- `Matplotlib` & `Seaborn`
- `Scikit-Learn` & `KaggleHub`

## Cara Menjalankan Proyek
1. Kloning repositori ini:
   ```bash
   git clone https://github.com
   ```
2. Buka file `Klasifikasi_Ekspresi_Wajah_CNN (2).ipynb` di **Google Colab** (disarankan menggunakan runtime GPU).
3. Jalankan seluruh sel kode secara berurutan dari **Tahap 1** hingga **Tahap 11**. Pada Tahap 11, Anda dapat mengunggah foto wajah baru untuk melihat hasil prediksi tingkat kepuasannya.
