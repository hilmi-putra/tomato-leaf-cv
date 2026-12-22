# Panduan Cara Menjalankan Project `tomato-leaf-cv`

Catatan praktis untuk menjalankan pipeline **Klasifikasi Penyakit Daun Tomat** di **lokal (Windows / PowerShell)** maupun di **Google Colab (GPU)**.

> **Ringkasan Environment Lokal**
> - Python: `3.12.10`
> - Virtual environment: `.venv` (sudah berisi `torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`, OpenCV, scikit-learn, Streamlit, dll.)
> - Perangkat grafis lokal: `Intel(R) Iris(R) Xe Graphics` (CPU-only, tanpa CUDA) — **training disarankan di Google Colab (T4 GPU)**, sedangkan demo Streamlit & evaluasi ringan bisa dijalankan di lokal.

---

## 1. Mengaktifkan Virtual Environment (Lokal — PowerShell)

Dari root folder project (`tomato-leaf-cv`):

```powershell
.\.venv\Scripts\Activate.ps1
```

Setelah aktif, prompt terminal akan diawali `(.venv)`.

> **Jika muncul error ExecutionPolicy** saat mengaktifkan `.venv`, gunakan salah satu cara berikut:
> - Izinkan sementara untuk sesi PowerShell saat ini:
>   ```powershell
>   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
>   .\.venv\Scripts\Activate.ps1
>   ```
> - Atau panggil executable di `.venv` secara langsung tanpa aktivasi:
>   ```powershell
>   .\.venv\Scripts\python.exe -m src.prepare_data ...
>   .\.venv\Scripts\streamlit.exe run app.py
>   ```

---

## 2. Persiapan Dataset (Anti-Data Leakage)

### Setup otomatis dari Kaggle

Jalankan dari root proyek setelah instalasi Python. Perintah ini mengunduh [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease), menyesuaikan nama enam folder tomat, membersihkan duplikat dan membuat split. Langkah manual di bawah dapat dilewati.

```powershell
.\.venv\Scripts\python.exe -m src.setup_data
```

Arsip publik disimpan di `data/raw/plantdisease.zip` dan digunakan kembali pada eksekusi berikutnya. Perintah ini memerlukan curl. Jika komputer berpindah atau lokasi proyek berubah, jalankan ulang karena CSV menyimpan path absolut. Gunakan gambar asli tanpa augmentasi awal.

### Struktur folder yang dibutuhkan
```text
data/
└── raw/
    ├── Tomato___Bacterial_spot/
    ├── Tomato___Early_blight/
    ├── Tomato___Late_blight/
    ├── Tomato___Leaf_Mold/
    ├── Tomato___Septoria_leaf_spot/
    └── Tomato___healthy/
```

*(Kelas `Tomato___Tomato_mosaic_virus` dikecualikan karena jumlahnya < 500 citra.)*

### Jalankan pembersihan & split `70/15/15`
```powershell
python -m src.prepare_data `
  --raw-dir data/raw `
  --out-dir data/splits `
  --classes Tomato___Bacterial_spot Tomato___Early_blight Tomato___Late_blight Tomato___Leaf_Mold Tomato___Septoria_leaf_spot Tomato___healthy `
  --min-per-class 500 `
  --max-per-class 1000 `
  --seed 42
```

Output yang dihasilkan di `data/splits/`:
- `train.csv`, `val.csv`, `test.csv` (terverifikasi bebas duplikat `filepath`, `SHA-256`, dan `dHash`)
- `split_summary.json`

---

## 3. Training Model

### Opsi A — Google Colab (T4 GPU) *(Disarankan)*
1. Buka Google Colab lalu unggah atau buka [Colab_Pipeline.ipynb](../notebooks/Colab_Pipeline.ipynb).
2. Ubah runtime ke GPU: **Runtime → Change runtime type → T4 GPU**.
3. Pilih **Run all**. Jika diminta pada sel 2, unggah `notebooks/leafcheck_colab.zip` yang berisi kode Python dan requirements. Untuk membuat ulang paket setelah perubahan kode, jalankan dari root proyek dengan PowerShell:

   ```powershell
   .\.venv\Scripts\python.exe -m zipfile -c notebooks/leafcheck_colab.zip src requirements.txt
   ```

4. Sel 3 mengunduh dataset publik dan membuat split di Colab. Sel 4 menampilkan jumlah data. Sel 5A?5C melatih tiga model, kemudian sel 6?8 mengevaluasi hasil.
5. Sel 9 mengunduh `leafcheck_results.zip`. Ekstrak hanya folder `outputs/` ke root proyek lokal untuk Next.js atau Streamlit. Pertahankan CSV lokal karena path Colab berbeda.

   ```text
   outputs/
   ├── resnet50_exp1/
   │   └── best_model.pt
   ├── effnetb0_exp1/
   │   └── best_model.pt
   ├── effnetb0_tuned/
   │   └── best_model.pt
   ├── eval_resnet50_exp1/
   │   ├── metrics.json
   │   ├── confusion_matrix.png
   │   └── test_predictions.csv
   ├── eval_effnetb0_exp1/
   │   └── ...
   └── eval_effnetb0_tuned/
       └── ...
   ```

### Opsi B — Lokal (CPU)
Bisa dijalankan dengan perintah yang sama (namun akan jauh lebih lambat dibanding GPU Colab; tambahkan `--num-workers 0` di Windows jika mengalami kendala multiprocessing DataLoader):

```powershell
# Baseline A: ResNet50
python -m src.train `
  --model resnet50 `
  --epochs-freeze 5 --epochs-ft 12 `
  --lr-head 1e-3 --lr-backbone 1e-4 `
  --batch-size 32 --num-workers 0 --label-smoothing 0.05 `
  --seed 42 --run-name resnet50_exp1

# Model B: EfficientNet-B0
python -m src.train `
  --model efficientnet_b0 `
  --epochs-freeze 5 --epochs-ft 12 `
  --lr-head 1e-3 --lr-backbone 1e-4 `
  --batch-size 32 --num-workers 0 --label-smoothing 0.05 `
  --seed 42 --run-name effnetb0_exp1

# Model C: EfficientNet-B0 (Hyperparameter Tuning)
python -m src.train `
  --model efficientnet_b0 `
  --epochs-freeze 5 --epochs-ft 15 `
  --lr-head 5e-4 --lr-backbone 5e-5 --weight-decay 1e-2 `
  --dropout 0.35 --label-smoothing 0.1 `
  --batch-size 32 --num-workers 0 `
  --seed 42 --run-name effnetb0_tuned
```

---

## 4. Evaluasi Test Set & Error Analysis

```powershell
python -m src.eval `
  --checkpoint outputs/effnetb0_tuned/best_model.pt `
  --test-csv data/splits/test.csv `
  --out-dir outputs/eval_effnetb0_tuned `
  --num-workers 0
```

Output utama di `outputs/eval_effnetb0_tuned/`:
- `metrics.json` — Accuracy, Macro/Weighted Precision, Recall, F1, dan `classification_report`
- `confusion_matrix.png` & `confusion_matrix_counts.png`
- `test_predictions.csv`
- `error_analysis/top_errors_gradcam.png` & `misclassified_samples.csv`

---

## 5. Menjalankan Aplikasi Demo Streamlit

Pastikan `.venv` sudah aktif, lalu jalankan:

```powershell
streamlit run app.py
```

Atau langsung tanpa aktivasi:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Browser akan terbuka di `http://localhost:8501`. Fitur yang tersedia:
- **Prediksi Tunggal + Grad-CAM**: unggah gambar daun (JPG/PNG/BMP/WEBP) untuk melihat prediksi, confidence, margin top-1 vs top-2, kualitas citra (resolusi, blur score, rasio hijau), dan heatmap Grad-CAM.
- **Batch Test & Ekspor CSV**: prediksi banyak gambar sekaligus dan unduh hasil dalam format CSV (termasuk tombol unduh `test_predictions.csv` jika sudah ada di `outputs/`).
- **Ringkasan Eksperimen**: membandingkan metrik dari semua `metrics.json` serta menampilkan `confusion_matrix.png`.

Tekan `Ctrl + C` di terminal untuk menghentikan server Streamlit.

---

## 6. Catatan & Troubleshooting Singkat

- **Peringatan `best_model.pt belum ditemukan` di Streamlit**: wajar jika belum melakukan training atau belum menyalin checkpoint dari Colab ke `outputs/<nama_run>/best_model.pt`. Anda juga bisa memasukkan path manual checkpoint di sidebar.
- **Startup pertama agak lambat (~20–40 detik)**: normal karena cold import `torch`, `torchvision`, dan `opencv` di Windows.
- **Menggunakan PyTorch terbaru dengan CUDA di Colab**: `src/train.py` masih memakai `torch.cuda.amp.autocast` / `GradScaler` (dapat memunculkan *deprecation warning* di PyTorch baru, tetapi tetap berjalan normal).
- **Format penamaan arsip pengumpulan Edlink**:
  `tugas.Applied.AI.Reg[A, B1, B2].Kelas.NIM1.NIM2.NIM3.<ext>`

## 7. Next.js frontend (Leafcheck)

Run these commands in PowerShell from the repository root with Node.js 22+ and the project Python environment installed.

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run dev
```

Open http://localhost:3000. Stop with Ctrl+C. Only repeat npm ci after dependency changes or a fresh checkout.

- The local Next.js server invokes src.web_predict using .venv/Scripts/python.exe on Windows or .venv/bin/python on Unix. It falls back to python on PATH. No separate Streamlit process is needed.
- For predictions, finish sections 1–3 or place a trusted trained checkpoint in outputs/<run>/best_model.pt. Refresh the page after adding a model. Each request loads the selected model once. The first prediction may take a while on CPU.
- Use one photo for Grad-CAM or upload up to 20 images per batch. The limit is 30 MB combined and 16 megapixels per image, with both dimensions at least 64 px.
- Experiments reads metrics.json and optional confusion_matrix.png and test_predictions.csv from each evaluation directory under outputs/ (section 4).
- This demo is intended for local use. Keep the repository and Python environment together with frontend.
