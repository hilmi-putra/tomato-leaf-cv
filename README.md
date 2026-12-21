# Klasifikasi Penyakit Daun Tomat (Opsi A — Applied AI)

Implementasi **Image Classification** berbasis **Transfer Learning & Fine-Tuning** menggunakan **PyTorch**, **OpenCV**, dan **Streamlit** untuk Tugas Besar *Applied AI* (Dept. Informatika – Universitas Widyatama).

## Fitur Utama
- **Anti-Data Leakage**: Validasi korup, deduplikasi exact (`SHA-256`) & near-duplicate (`dHash`), serta *stratified split* `70/15/15` (train/val/test) dengan `assert` disjoint antar split.
- **Domain-Relevant Augmentation**: Diterapkan *hanya* pada data `train` (random crop, flip, rotasi, color jitter, random erasing).
- **Komparasi Arsitektur & Two-Stage Fine-Tuning**: `ResNet50` vs `EfficientNet-B0` (opsional `MobileNetV3-Large`) dengan *layer freezing* (Stage 1) lalu *unfreeze* bertahap dengan *differential learning rate* (Stage 2).
- **Evaluasi Lengkap & Error Analysis**: Accuracy, Macro/Weighted F1-Score, Confusion Matrix, ekspor `test_predictions.csv`, dan grid *Grad-CAM* untuk kasus salah prediksi paling yakin.
- **Streamlit Demo Aman**: Validasi input korup/resolusi rendah, deteksi blur (Laplacian variance), *advisory check* rasio warna daun, *confidence & margin thresholding* untuk input di luar dataset (OOD), serta ekspor batch prediksi ke CSV.

## Struktur Proyek
```text
tomato-leaf-cv/
├── app.py                        # Aplikasi demo Streamlit (upload + Grad-CAM + CSV)
├── requirements.txt              # Dependensi Python
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py                 # Konfigurasi default & daftar kelas
│   ├── utils.py                  # Seed, dHash, validasi kualitas citra, device
│   ├── prepare_data.py           # Filter >=500/kelas, dedup, stratified split anti-leakage
│   ├── dataset.py                # PyTorch Dataset & transformasi train/val/test
│   ├── models.py                 # Factory ResNet50 / EfficientNetB0 / MobileNetV3 + freeze/unfreeze
│   ├── train.py                  # Training 2-stage + AMP + early stopping (Macro F1)
│   ├── gradcam.py                # Hook-based Grad-CAM + overlay OpenCV
│   ├── eval.py                   # Evaluasi test set, confusion matrix, CSV, error analysis
│   └── inference.py              # Inferensi aman + OOD/blur guard + Grad-CAM
├── notebooks/
│   └── Colab_Pipeline.ipynb      # Runner siap jalan di Google Colab (GPU)
└── docs/
    ├── poster_dan_ppt.md         # Draft Poster, outline PPT, contoh perhitungan, tabel tim
    ├── outline_laporan_ieee.md   # Kerangka paper IEEE 4-6 halaman
    └── pernyataan_anti_plagiarisme.md
```

## Quick Start (Lokal / Google Colab)

### 1. Instalasi
```bash
pip install -r requirements.txt
```

### 2. Persiapan Dataset (PENTING: Anti-Leakage)
Gunakan **PlantVillage versi original (non-augmented)** dari Kaggle (hindari dataset *pre-augmented* agar tidak terjadi *data leakage* antara train/val/test). Gunakan minimal **5 kelas** dengan jumlah **≥ 500 citra/kelas** (kecualikan `Tomato___Tomato_mosaic_virus` karena < 500 citra).

```bash
python -m src.prepare_data \
  --raw-dir data/raw \
  --out-dir data/splits \
  --min-per-class 500 \
  --seed 42
```

### 3. Eksperimen Komparatif (Model + Fine-Tuning + Hyperparameter)
```bash
# Baseline A: ResNet50 (2-stage freezing -> fine-tuning)
python -m src.train --model resnet50 --epochs-freeze 5 --epochs-ft 15 --lr-head 1e-3 --lr-backbone 1e-4 --batch-size 32 --run-name resnet50_exp1

# Model B: EfficientNet-B0 (2-stage freezing -> fine-tuning)
python -m src.train --model efficientnet_b0 --epochs-freeze 5 --epochs-ft 15 --lr-head 1e-3 --lr-backbone 1e-4 --batch-size 32 --run-name effnetb0_exp1

# Contoh Hyperparameter Tuning (LR & Label Smoothing)
python -m src.train --model efficientnet_b0 --epochs-freeze 5 --epochs-ft 20 --lr-head 5e-4 --lr-backbone 5e-5 --weight-decay 1e-2 --label-smoothing 0.1 --run-name effnetb0_tuned
```

### 4. Evaluasi Test Set, CSV Prediksi, & Error Analysis
```bash
python -m src.eval \
  --checkpoint outputs/effnetb0_tuned/best_model.pt \
  --test-csv data/splits/test.csv \
  --out-dir outputs/eval_effnetb0_tuned
```
Output utama: `metrics.json`, `confusion_matrix.png`, `test_predictions.csv`, dan `error_analysis/top_errors_gradcam.png`.

### 5. Jalankan Aplikasi Demo Streamlit
```bash
streamlit run app.py
```

## Format Arsip Pengumpulan Edlink
Format nama file **wajib** sesuai ketentuan:
`tugas.Applied.AI.Reg[A, B1, B2].Kelas.NIM1.NIM2.NIM3.<ext>`
Contoh: `tugas.Applied.AI.RegA.A.23508019.23508018.23508022.zip`
