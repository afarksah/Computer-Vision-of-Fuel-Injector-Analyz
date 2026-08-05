# 🔬 Fuel Spray CV Pipeline
**Computer Vision for Diesel Injector Nozzle Quality Control**

Sistem analisis otomatis kondisi spray nozzle injector diesel menggunakan Computer Vision.

---

## 📁 Struktur Proyek

```
fuel_spray_cv/
├── main.py                    # Entry point
├── requirements.txt
├── src/
│   ├── pipeline.py            # Orchestrator utama
│   ├── preprocessor.py        # Tahap 1: Image preprocessing
│   ├── detector.py            # Tahap 2: Deteksi area spray
│   ├── feature_extractor.py   # Tahap 3: Ekstraksi fitur
│   ├── classifier.py          # Tahap 4: Klasifikasi kondisi
│   ├── reporter.py            # Tahap 5: Generate laporan
│   └── utils/
│       ├── logger.py
│       └── visualizer.py      # Anotasi frame
├── data/
│   ├── raw/                   # Video/gambar mentah
│   ├── processed/             # Hasil preprocessing
│   └── labeled/               # Dataset berlabel
└── output/
    ├── reports/               # TXT, JSON, HTML report
    └── frames/                # Frame dengan anotasi
```

---

## ⚙️ Instalasi

```bash
pip install -r requirements.txt
```

---

## 🚀 Cara Pakai

```bash
# Demo dengan data sintetis (tidak perlu kamera/video)
python main.py --demo

# Analisis dari gambar tunggal
python main.py --input foto_spray.jpg

# Analisis dari video
python main.py --input video_spray.mp4

# Analisis dari folder gambar
python main.py --input ./data/raw/

# Dengan opsi lengkap
python main.py --input video.mp4 \
               --threshold-angle 15.0 \
               --threshold-symmetry 0.80 \
               --save-frames \
               --report
```

---

## 🔄 Alur Pipeline

```
INPUT (video/gambar)
      │
      ▼
┌─────────────────────────────────┐
│  1. PREPROCESSOR                │
│     - Resize ke 640×480         │
│     - Bilateral filter          │
│     - CLAHE contrast enhance    │
│     - Background subtraction    │
│     - Otsu thresholding         │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  2. DETECTOR                    │
│     - Morphological ops         │
│     - Contour detection         │
│     - Spray region isolation    │
│     - Convex hull               │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  3. FEATURE EXTRACTOR           │
│     - Cone angle (derajat)      │
│     - Symmetry index (0–1)      │
│     - Coverage area (px²)       │
│     - Spray density (0–1)       │
│     - Droplet count             │
│     - Leakage detection         │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  4. CLASSIFIER                  │
│     Rule-based scoring:         │
│     ✅ NORMAL   (penalty 0–30)  │
│     ⚠️ REPAIR   (penalty 31–65) │
│     ❌ REPLACE  (penalty 66+)   │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  5. REPORTER                    │
│     - Console summary           │
│     - .txt / .json / .html      │
│     - Annotated frames (opsional│
└─────────────────────────────────┘
```

---

## 📊 Fitur yang Diekstrak

| Fitur | Deskripsi | Target Normal |
|---|---|---|
| Cone Angle | Sudut semprotan spray | ~15° ±5° |
| Symmetry Index | Keseimbangan kiri-kanan | ≥ 0.80 |
| Spray Density | Kepadatan pixel spray | 0.20 – 0.85 |
| Coverage Area | Luas area spray (px²) | tergantung setup |
| Droplet Count | Estimasi jumlah droplet | — |
| Leakage | Tetesan saat nozzle idle | Tidak ada |

---

## 🗺️ Roadmap Upgrade

| Fase | Upgrade | Deskripsi |
|---|---|---|
| MVP | Rule-based ✅ | Sudah ada, tidak perlu data training |
| v2 | ML Classifier | Random Forest / SVM dengan 300+ data berlabel |
| v3 | Deep Learning | YOLOv8 untuk deteksi + CNN klasifikasi |
| v4 | Edge Deploy | Optimasi untuk Raspberry Pi / Jetson Nano |
| v5 | Real-time | Live camera feed + alert sistem |

---

## 📞 Untuk Klien

**Data yang dibutuhkan dari alat uji:**
1. Video/foto spray dalam 3 kondisi: Normal, Perlu Repair, Ganti Baru
2. Minimal 50 sampel per kondisi untuk rule-based tuning
3. Minimal 300 sampel per kondisi untuk upgrade ke ML model
