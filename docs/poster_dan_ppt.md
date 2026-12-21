# Draft Konten Poster & Outline Presentasi (PPT)

> **Catatan:** Isi angka metrik (`[X.XX]`) **hanya** dari hasil eksekusi aktual `outputs/eval_*/metrics.json`. Jangan pernah mengarang hasil eksperimen.

---

## A. Draft Konten Poster (Ukuran A2/A1 Portrait)

### Header
- **Judul:** *Klasifikasi Penyakit Daun Tomat Berbasis Transfer Learning & Fine-Tuning dengan Interpretabilitas Grad-CAM*
- **Subjudul:** Dept. Informatika – Universitas Widyatama | Tugas Besar *Applied AI* (Opsi A)
- **Identitas Tim:** Nama & NPM (Anggota 1, 2, 3)

### 1. Deskripsi Masalah (Studi Kasus)
- Penyakit daun tomat (*Bacterial Spot*, *Early Blight*, *Late Blight*, *Leaf Mold*, *Septoria Leaf Spot*) memiliki gejala lesi/bercak yang sangat mirip secara visual sehingga rawan salah identifikasi secara manual.
- Diperlukan sistem klasifikasi otomatis berbasis citra yang **akurat**, **dapat diinterpretasikan** (*Grad-CAM* untuk memastikan fokus pada lesi, bukan latar belakang), dan **aman** terhadap input di luar domain (*OOD guard*).

### 2. Pra-pemrosesan & Manajemen Data
- **Dataset:** PlantVillage (6 kelas daun tomat, masing-masing ≥ 500 citra, kecualikan *Tomato mosaic virus* karena < 500 citra).
- **Pembersihan & Anti-Leakage:** Filter korup/resolusi kecil (`< 64 px`), deduplikasi exact (`SHA-256`) & near-duplicate (`dHash`).
- **Splitting:** *Stratified Split* **70% Train / 15% Val / 15% Test** (assertion *zero overlap*).
- **Augmentasi (Train Only):** *RandomResizedCrop*, *Horizontal/Vertical Flip*, *Rotation ±20°*, *ColorJitter*, *RandomErasing* + Normalisasi ImageNet.

### 3. Rancangan Metode & Model
- **Diagram Alur:** Citra Input → Preprocessing → Pre-trained Backbone → Custom Head (`Dropout + Linear`) → Softmax → Prediksi + Grad-CAM.
- **Strategi 2-Tahap:**
  - *Stage 1 (Layer Freezing):* Bekukan backbone, latih *classifier head* (`AdamW`, `lr=1e-3`).
  - *Stage 2 (Fine-Tuning):* Buka blok konvolusi akhir dengan *differential LR* (`backbone=1e-4 / 5e-5`, `head=0.3×lr_head`), `CosineAnnealingLR`, *label smoothing*, *early stopping* berbasis **Macro F1**.
- **Komparasi:** `ResNet50` vs. `EfficientNet-B0` vs. `EfficientNet-B0 (Tuned)`.

### 4. Hasil Evaluasi & Analisis (Isi dari `metrics.json`)
| Eksperimen | Model | Accuracy | Macro F1 | Weighted F1 | Error Count |
|---|---|---:|---:|---:|---:|
| Exp 1 | ResNet50 | `[isi]` | `[isi]` | `[isi]` | `[isi]` |
| Exp 2 | EfficientNet-B0 | `[isi]` | `[isi]` | `[isi]` | `[isi]` |
| Exp 3 | EfficientNet-B0 (Tuned) | `[isi]` | `[isi]` | `[isi]` | `[isi]` |

- Sisipkan 3 visualisasi: **Confusion Matrix**, **Kurva Training Stage 1 → Stage 2**, dan **Grid Grad-CAM (Benar vs Salah Prediksi)**.
- Highlight 1–2 temuan *error analysis* utama (mis. kemiripan lesi awal *Early Blight* vs *Septoria Leaf Spot* atau pengaruh pencahayaan/background).

### 5. Kesimpulan & Pengembangan Lanjutan
- Ringkas arsitektur terbaik & peningkatan dari *layer freezing* ke *fine-tuning* / *hyperparameter tuning*.
- Aplikasi Streamlit berhasil melakukan inferensi interaktif, visualisasi Grad-CAM, ekspor CSV, dan peringatan input buram/OOD.
- Saran ke depan: uji pada citra lapangan (*PlantDoc* / akuisisi kamera mandiri) untuk memperkecil *domain gap* laboratorium-ke-lapangan.

---

## B. Outline Slide Presentasi (10–12 Slide)

1. **Slide 1 — Judul & Anggota Tim** (Logo Widyatama, judul, NPM/Nama, kelas).
2. **Slide 2 — Latar Belakang & Rumusan Masalah** (Kemiripan visual lesi penyakit tomat, tujuan Opsi A).
3. **Slide 3 — Pemilihan Dataset & Eksplorasi Data** (Grafik distribusi ≥ 500 citra/kelas, alasan menolak kelas `< 500` & menghindari versi *pre-augmented* Kaggle).
4. **Slide 4 — Preprocessing, Augmentasi & Splitting Anti-Leakage** (Pipeline `SHA-256` + `dHash` + *stratified 70/15/15* + visualisasi contoh citra sebelum/sesudah augmentasi).
5. **Slide 5 — Arsitektur & Strategi Two-Stage Fine-Tuning** (Perbandingan parameter `ResNet50` vs `EfficientNet-B0`, *layer freezing* → *differential LR*).
6. **Slide 6 — Contoh Perhitungan Input → Output (Wajib Sesuai Soal)**
   - **Langkah 1 (Resize & Normalisasi):** Piksel `R = 128` (`x = 128/255 = 0.5020`), `mean_R = 0.485`, `std_R = 0.229` → $x'_R = (0.5020 - 0.485) / 0.229 \approx +0.0741$. Tensor input menjadi `(1, 3, 224, 224)`.
   - **Langkah 2 (Feature Extractor + GAP):** Feature map akhir EfficientNet-B0 `(1, 1280, 7, 7)` → Global Average Pooling → vektor fitur `(1, 1280)`.
   - **Langkah 3 (Classifier Head):** `Dropout` (nonaktif saat eval) + `Linear(1280 → 6)` menghasilkan *logits* ilustratif, mis. `z = [0.2, 3.8, 1.1, -0.4, 0.9, -1.2]`.
   - **Langkah 4 (Softmax):** $p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$. Dengan $e^{3.8}\approx 44.70$, total $\sum e^{z_j} \approx 52.89$ → $p_{\text{Early blight}} \approx 84.5\%$ (prediksi Top-1), `Top-2` = `Late blight` ($\approx 5.7\%$), `Margin` $\approx 78.8\%$ (melewati ambang batas 60% / 15% → **Status: Yakin**).
   - **Langkah 5 (Grad-CAM):** Bobot kanal $\alpha_k = \frac{1}{Z}\sum_{u,v}\frac{\partial z_c}{\partial A^k_{uv}}$, heatmap $L_c = \text{ReLU}(\sum_k \alpha_k A^k)$ lalu di-*resize* ke ukuran citra asli & di-*overlay* dengan `cv2.COLORMAP_JET`.
7. **Slide 7 — Skenario Eksperimen & Hasil Komparatif** (Tabel perbandingan `ResNet50` vs `EfficientNet-B0` vs `Tuned` + kurva konvergensi).
8. **Slide 8 — Evaluasi Mendalam (F1-Score & Confusion Matrix)** (Analisis kelas dengan recall/precision terendah, bukan hanya akurasi).
9. **Slide 9 — Error Analysis & Interpretabilitas Grad-CAM** (2–4 contoh salah prediksi beserta penyebab teknis: lesi tumpang tindih, bayangan, daun sebagian terpotong, fokus latar belakang).
10. **Slide 10 — Demo Purwarupa Streamlit (Screenshot Output Program)** (Screenshot tab Prediksi Tunggal + Grad-CAM, uji kasus input di luar dataset/blur, dan tab Batch Ekspor CSV).
11. **Slide 11 — Deskripsi Detail Pekerjaan Anggota (Tabel 1)**

| NPM | Nama | Pekerjaan | Rincian Pekerjaan |
|---|---|---|---|
| `[NIM1]` | `[Nama Ketua]` | Arsitektur Model, Training & Koordinator | 1. Desain `src/models.py` (`create_model`, `freeze_backbone`, `unfreeze_for_finetuning`)<br>2. Training 2-stage & hyperparameter tuning (`src/train.py`)<br>3. Penandatanganan Pernyataan Anti-Plagiarisme & upload arsip Edlink<br>4. Integrasi GitHub & `README.md` |
| `[NIM2]` | `[Nama Anggota 2]` | Data Engineering & Evaluasi | 1. Seleksi & verifikasi lisensi dataset publik (≥ 500/kelas)<br>2. Pembersihan korup, deduplikasi `SHA-256`/`dHash`, & split anti-leakage (`src/prepare_data.py`)<br>3. Pipeline augmentasi (`src/dataset.py`)<br>4. Evaluasi F1/CM, ekspor CSV, & *error analysis* (`src/eval.py`) |
| `[NIM3]` | `[Nama Anggota 3]` | Grad-CAM, Aplikasi Demo & Dokumentasi | 1. Implementasi Grad-CAM OpenCV (`src/gradcam.py`)<br>2. Wrapper inferensi aman & OOD/blur guard (`src/inference.py`)<br>3. Aplikasi web Streamlit (`app.py`)<br>4. Penyusunan Poster, Slide PPT, & draft Laporan IEEE |

*(Jika tim terdiri dari 2 orang, gabungkan poin Grad-CAM + Dokumentasi ke Anggota 1 & 2 secara proporsional.)*

12. **Slide 12 — Kesimpulan & Saran Pengembangan** (Ringkasan capaian + limitasi *domain shift* + Q&A).
