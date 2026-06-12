# 🌿 MorindaClassify

**MorindaClassify** adalah aplikasi web berbasis Flask untuk klasifikasi tingkat kematangan buah mengkudu (*Morinda citrifolia*) menggunakan ekstraksi fitur **HSV** dan **GLCM** yang diklasifikasikan dengan model **Support Vector Machine (SVM)**. 

Sistem mengklasifikasikan buah ke dalam tiga kategori: **Mentah**, **Setengah Matang**, dan **Matang**, lengkap dengan visualisasi fitur dan penjelasan alasan klasifikasi (reasoning).

---

## ✨ Fitur Utama

- Upload gambar buah mengkudu (JPG/PNG)
- Ekstraksi fitur **HSV**: H_mean, H_std, S_mean, S_std, V_mean, V_std
- Ekstraksi fitur **GLCM** (4 sudut — 0°, 45°, 90°, 135°): Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM
- Normalisasi kecerahan menggunakan **CLAHE**
- Klasifikasi kematangan dengan model **SVM (RBF kernel)** — akurasi ±82%
- Visualisasi matriks GLCM per sudut
- Penjelasan hasil klasifikasi (reasoning) berdasarkan nilai fitur
- Tampilan gambar hasil preprocessing (normalized & grayscale)

---

## 🧪 Kategori Klasifikasi

| Kelas | Deskripsi |
|---|---|
| **Mentah (Belum Matang)** | Buah masih hijau, keras, saturasi tinggi — belum siap panen |
| **Setengah Matang** | Buah dalam fase transisi kematangan, warna mulai berubah |
| **Matang** | Buah matang penuh, warna putih kekuningan — siap panen |

---

## ⚙️ Metode yang Digunakan

**Preprocessing**
- CLAHE (Contrast Limited Adaptive Histogram Equalization) untuk normalisasi kecerahan

**Ekstraksi Fitur**
- Fitur warna **HSV** (mean & std tiap channel)
- Fitur tekstur **GLCM** (Gray Level Co-occurrence Matrix)

**Klasifikasi**
- Support Vector Machine (SVM) — kernel RBF

---

## 🛠️ Teknologi yang Digunakan

- Python
- Flask
- OpenCV
- NumPy
- Scikit-image
- Scikit-learn
- HTML, CSS, JavaScript

---

## 📁 Struktur Project

```
morinda-classify/
│
├── app.py                  # Backend Flask + Feature Extraction + Classifier
├── requirements.txt        # Dependencies Python
├── README.md
│
├── model/
│   └── svm_pipeline.pkl    # Model SVM hasil training (Google Colab)
│
└── templates/
    └── index.html          # Frontend (HTML/CSS/JS)
```

---

## 🚀 Instalasi & Menjalankan

### 1. Clone Repository
```bash
git clone https://github.com/<username>/morinda-classify.git
cd morinda-classify
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Jalankan Aplikasi
```bash
python app.py
```

### 4. Buka Browser
```
http://127.0.0.1:5000
```

---

## 📖 Cara Penggunaan

1. Buka aplikasi melalui browser.
2. Upload gambar buah mengkudu.
3. Sistem melakukan preprocessing (CLAHE) dan ekstraksi fitur HSV + GLCM.
4. Model SVM melakukan klasifikasi tingkat kematangan.
5. Hasil prediksi, probabilitas tiap kelas, visualisasi matriks GLCM, dan reasoning ditampilkan.

---

## 👥 Anggota Kelompok

- Putu Widya Syahrani (065123062)
- Safina Mutiara Ditha (065123071)

## 🎓 Informasi Akademik

**Mata Kuliah:** Pengolahan Citra
**Dosen Pengampu:** Arie Qur'ania, S.Kom., M.Kom
