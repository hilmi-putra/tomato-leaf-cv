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

Gunakan dataset **PlantVillage versi original (non-augmented)** dari Kaggle (hindari versi *pre-augmented* agar tidak terjadi kebocoran data antara `train`/`val`/`test`).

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
3. Pastikan file project `tomato-leaf-cv` sudah ada di Colab (clone dari GitHub atau mount dari Google Drive).
4. Jalankan sel secara berurutan dari atas ke bawah:
   - Sel 1–2: cek GPU & install `requirements.txt`
   - Sel 3: unduh dataset PlantVillage dari Kaggle (`kaggle.json`)
   - Sel 4: jalankan `src.prepare_data`
   - Sel 5A–5C: training `ResNet50`, `EfficientNet-B0`, dan `EfficientNet-B0 (tuned)`
   - Sel 6–8: evaluasi `test.csv`, tabel metrik, confusion matrix, dan Grad-CAM error analysis
   - Sel 9: zip ringkasan output untuk diunduh
5. Untuk dipakai di demo Streamlit lokal, unduh dan simpan file hasil dari Colab ke folder lokal:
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
