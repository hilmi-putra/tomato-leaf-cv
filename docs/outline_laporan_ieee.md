# Kerangka Laporan Teknis — Format Paper IEEE (4–6 Halaman)

> Gunakan template LaTeX / Word resmi **IEEE Conference (2 kolom)** (`IEEEtran`). Target panjang: **4–6 halaman** (opsional dalam tugas, tetapi sangat meningkatkan skor Rubrik #5: Laporan & Presentasi = 15%).

## Judul & Penulis
- **Judul:** *Comparative Transfer Learning and Fine-Tuning with Grad-CAM Interpretability for Tomato Leaf Disease Classification* (atau Bahasa Indonesia yang konsisten).
- **Penulis:** `[Nama 1], [Nama 2], [Nama 3]` — Departemen Informatika, Universitas Widyatama, Bandung, Indonesia.

## Abstract (±150–200 kata)
- 1 kalimat masalah (kemiripan visual penyakit daun tomat).
- 1–2 kalimat metode (dataset PlantVillage ≥ 500/kelas, *anti-leakage split*, `ResNet50` vs `EfficientNet-B0`, *2-stage fine-tuning*, Grad-CAM, demo Streamlit).
- 1–2 kalimat hasil kuantitatif utama (**Macro F1**, Accuracy, jumlah error dari test set).
- 1 kalimat kontribusi praktis / kesimpulan.
- **Keywords:** *Image Classification, Transfer Learning, Fine-Tuning, Grad-CAM, PlantVillage, Error Analysis.*

## I. Introduction (0.5–0.75 halaman)
- Urgensi deteksi dini penyakit tanaman tomat.
- Tantangan teknis: kemiripan visual antar lesi, *overfitting*, *black-box model*, risiko *data leakage*.
- Kontribusi penelitian (3 bullet ringkas: *anti-leakage pipeline*, studi komparatif arsitektur + tuning, aplikasi interaktif dengan *OOD guard*).

## II. Related Work / Background (0.5 halaman)
- Ringkasan singkat *Convolutional Neural Networks* & *Transfer Learning* (rujuk Chollet & Watson 3rd Ed. dan CS231n sesuai PDF tugas).
- Perbedaan arsitektural `ResNet50` (residual skip connections) vs `EfficientNet-B0` (compound scaling & MBConv).
- Konsep *Grad-CAM* untuk interpretabilitas model visi komputer.

## III. Methodology (1.5 halaman)
- **A. Dataset & Exploratory Data Analysis:** Tabel jumlah citra awal vs bersih per kelas, alasan mengeluarkan kelas `< 500`.
- **B. Anti-Leakage Cleaning & Data Splitting:** Alur validasi korup → `SHA-256` → `dHash` → *Stratified 70/15/15*.
- **C. Data Augmentation & Normalization:** Parameter transformasi *train* vs *eval*.
- **D. Model Architecture & Two-Stage Fine-Tuning:** Diagram alur + penjelasan *Stage 1 (Freeze)* vs *Stage 2 (Unfreeze + differential LR)* + fungsi loss (*Cross-Entropy + Label Smoothing*).
- **E. Explainability & Safe Deployment:** Rumus singkat Grad-CAM, metrik deteksi kualitas citra (*Laplacian variance*), dan ambang batas *confidence/margin* di Streamlit.

## IV. Experimental Results & Discussion (1.5–2 halaman)
- **A. Environment & Hyperparameter Setup:** GPU Colab (mis. T4), seed=42, batch size, optimizer, tabel konfigurasi eksperimen.
- **B. Quantitative Comparison:** Tabel perbandingan `Accuracy`, `Macro Precision`, `Macro Recall`, `Macro F1`, `Weighted F1`, `Error Count`, dan waktu latih.
- **C. Training Dynamics & Confusion Matrix:** Gambar kurva loss/F1 (tandai titik *unfreeze*) dan *normalized confusion matrix* model terbaik.
- **D. Qualitative Grad-CAM & Error Analysis (Kunci Rubrik #3 — 25%):**
  - Tampilkan 2 contoh prediksi benar (fokus pada lesi).
  - Tampilkan 4–8 kasus salah prediksi paling yakin + hipotesis penyebab (kemiripan tahap awal penyakit, bayangan/pencahayaan ekstrem, latar belakang mengganggu).
- **E. Prototype Demo & OOD Handling:** Screenshot aplikasi Streamlit + hasil uji input non-daun / buram.

## V. Conclusion & Future Work (0.3–0.5 halaman)
- Ringkasan jawaban atas rumusan masalah.
- Keterbatasan (citra laboratorium PlantVillage vs kondisi lapangan).
- Arah lanjutan: domain adaptation, kuantisasi/ONNX untuk perangkat mobile, penambahan dataset *real-world*.

## References
1. F. Chollet and M. Watson, *Deep Learning with Python*, 3rd ed. [Online]. Available: https://deeplearningwithpython.io/
2. Stanford CS231n, *Convolutional Neural Networks for Visual Recognition*. [Online]. Available: https://cs231n.github.io/convolutional-networks/
3. K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in *Proc. IEEE CVPR*, 2016.
4. M. Tan and Q. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," in *Proc. ICML*, 2019.
5. R. R. Selvaraju *et al.*, "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization," in *Proc. IEEE ICCV*, 2017.
6. D. Hughes and M. Salathé, "An Open Access Repository of Images on Plant Health to Enable the Development of Mobile Disease Diagnostics," *arXiv:1511.08060*, 2015.
