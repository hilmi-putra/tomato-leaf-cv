# Leafcheck — Klasifikasi Penyakit Daun Tomat

Leafcheck menganalisis foto daun tomat dan menampilkan prediksi untuk lima penyakit serta satu kelas daun sehat. Aplikasi ini menggunakan **Next.js 16**, **PyTorch**, dan **OpenCV**. Peta panas Grad-CAM membantu pengguna melihat bagian gambar yang paling memengaruhi prediksi.

Proyek Applied AI, Opsi A · Departemen Informatika, Universitas Widyatama

## Mahasiswa pengembang

Proyek ini dikerjakan oleh mahasiswa:

1. **Hilmi Abdurrafi Putra Setiawan** — NPM 260631001
2. **Priyanto Perdana Kusumah** — NPM 260635003

[Menjalankan aplikasi](#menjalankan-aplikasi) · [Dataset](#dataset) · [Training](#training) · [Hasil evaluasi](#hasil-evaluasi)

## Menjalankan aplikasi

Jalankan perintah berikut di PowerShell dari folder `tomato-leaf-cv`. Jika dependensi dan model sudah tersedia, cukup jalankan perintah ini.

```powershell
npm.cmd --prefix frontend run dev
```

Buka [Leafcheck di localhost:3000](http://localhost:3000). Pilih **Single image**, pilih model, lalu unggah foto daun. Tekan `Ctrl+C` di terminal untuk menghentikan server.

### Instalasi pertama

Gunakan Python 3.12 dan Node.js 22 atau lebih baru dengan npm. Server Next.js akan menjalankan Python dari `.venv` saat menerima permintaan analisis.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm.cmd --prefix frontend ci
```

**Setelah clone**, halaman dapat dibuka tanpa dataset atau model. Untuk melakukan prediksi, siapkan minimal satu checkpoint tepercaya di `outputs/<nama_eksperimen>/best_model.pt`. Jika belum memiliki checkpoint, ikuti bagian [Training](#training).

### Memasang model dan hasil eksperimen

Jika sudah memiliki `leafcheck_results.zip` dari Colab, ekstrak folder `outputs/` ke root proyek. Pertahankan `data/splits/` lokal karena CSV dari Colab menggunakan lokasi file di lingkungan Colab.

```text
tomato-leaf-cv/
├── frontend/
├── src/
└── outputs/
    ├── effnetb0_exp1/
    │   └── best_model.pt
    └── eval_effnetb0_exp1/
        ├── metrics.json
        ├── confusion_matrix.png
        └── test_predictions.csv
```

Muat ulang halaman untuk memperbarui daftar model dan eksperimen. Jika Windows menampilkan kesalahan `PosixPath` saat membuka checkpoint dari Linux, ikuti langkah ekspor pada bagian [Training](#training).

### Fitur

| Menu | Fungsi |
| --- | --- |
| **Single image** | Pratinjau foto, prediksi, probabilitas tiap kelas, kualitas gambar, dan Grad-CAM. |
| **Batch analysis** | Analisis hingga 20 foto sekaligus dan unduh hasilnya sebagai CSV. |
| **Experiments** | Bandingkan akurasi dan Macro F1, lihat confusion matrix, dan unduh prediksi data uji. |
| **Photo guide** | Panduan mengambil foto satu daun dengan pencahayaan merata. |

Format yang diterima meliputi JPEG, PNG, WebP, dan BMP. Setiap sisi gambar minimal 64 piksel, resolusi maksimal 16 megapiksel per gambar, dan ukuran total unggahan maksimal 30 MB.

Aplikasi menampilkan peringatan saat foto buram, rasio warna hijau rendah, atau prediksi kurang meyakinkan. Foto di luar enam kelas tetap dapat menghasilkan skor tinggi. Gunakan prediksi sebagai bahan pemeriksaan awal.

Demo Streamlit juga tersedia secara terpisah melalui `.\.venv\Scripts\streamlit.exe run app.py`.

## Dataset

[PlantVillage di Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) menyediakan gambar untuk enam kelas yang digunakan dalam proyek ini. Untuk menyiapkan data lokal, pastikan `curl` tersedia lalu jalankan perintah berikut.

```powershell
.\.venv\Scripts\python.exe -m src.setup_data
```

Skrip mengunduh arsip publik, mengekstrak kelas tomat yang dipilih, memeriksa gambar, dan menyaring duplikat menggunakan SHA-256 dan dHash. Setiap kelas harus memiliki minimal 500 gambar valid dan dibatasi hingga 1.000 gambar. Pembagian data dilakukan secara terstratifikasi dengan seed 42.

| Kelas | Jumlah gambar |
| --- | ---: |
| Bacterial Spot | 1.000 |
| Early Blight | 1.000 |
| Late Blight | 1.000 |
| Leaf Mold | 952 |
| Septoria Leaf Spot | 1.000 |
| Healthy | 1.000 |
| **Total** | **5.952** |

Pada eksperimen ini, **4.166** gambar digunakan untuk training, **893** untuk validasi, dan **893** untuk pengujian. Ringkasan ada di `data/splits/split_summary.json`. Augmentasi hanya diterapkan pada data training. Jalankan ulang setup jika lokasi proyek berubah karena CSV menyimpan path absolut.

## Training

Eksperimen membandingkan ResNet-50 dan EfficientNet-B0 dengan bobot awal ImageNet. Tahap pertama melatih kepala klasifikasi saat backbone dibekukan. Tahap kedua membuka sebagian lapisan backbone untuk fine-tuning dengan laju pembelajaran yang berbeda.

### Google Colab

1. Buat paket kode dari root proyek.

   ```powershell
   .\.venv\Scripts\python.exe -m zipfile -c notebooks/leafcheck_colab.zip src requirements.txt
   ```

2. Buka [Colab_Pipeline.ipynb](notebooks/Colab_Pipeline.ipynb) di [Google Colab](https://colab.research.google.com/), pilih runtime GPU, lalu jalankan sel secara berurutan.
3. Unggah `notebooks/leafcheck_colab.zip` saat diminta. Notebook mengunduh dataset, menyiapkan split, melatih tiga konfigurasi, dan mengevaluasinya.
4. Jika checkpoint akan dipakai di Windows, jalankan sel berikut di Colab **setelah evaluasi dan sebelum sel 9**. Sel ini menyimpan path pada metadata sebagai teks agar dapat dibaca lintas sistem operasi.

   ```python
   from pathlib import Path, PurePath
   import torch

   for path in Path("outputs").glob("*/best_model.pt"):
       checkpoint = torch.load(path, map_location="cpu", weights_only=False)
       checkpoint["args"] = {
           key: str(value) if isinstance(value, PurePath) else value
           for key, value in checkpoint["args"].items()
       }
       torch.save(checkpoint, path)
   ```

5. Jalankan sel 9 untuk mengunduh `leafcheck_results.zip`, lalu [pasang hasil eksperimen](#memasang-model-dan-hasil-eksperimen).

### Training lokal

Setelah setup dataset, gunakan nama eksperimen baru agar hasil sebelumnya tetap tersimpan. Training pertama memerlukan koneksi internet untuk mengunduh bobot awal.

```powershell
.\.venv\Scripts\python.exe -m src.train --model efficientnet_b0 --run-name effnetb0_local --epochs-freeze 5 --epochs-ft 12 --batch-size 32
.\.venv\Scripts\python.exe -m src.eval --checkpoint outputs/effnetb0_local/best_model.pt --test-csv data/splits/test.csv --out-dir outputs/eval_effnetb0_local
```

## Hasil evaluasi

Hasil berikut berasal dari `outputs/eval_*/metrics.json` untuk 893 gambar uji PlantVillage.

| Model | Folder checkpoint | Akurasi | Macro F1 | Salah klasifikasi |
| --- | --- | ---: | ---: | ---: |
| **EfficientNet-B0 · Baseline** | `effnetb0_exp1` | **99,33%** | **99,33%** | **6** |
| EfficientNet-B0 · Tuned | `effnetb0_tuned` | 98,43% | 98,44% | 14 |
| ResNet-50 · Baseline | `resnet50_exp1` | 98,43% | 98,43% | 14 |

EfficientNet-B0 baseline mengklasifikasikan 887 dari 893 gambar dengan benar. Kinerja pada foto lapangan dengan latar belakang, pencahayaan, atau kondisi daun yang berbeda masih perlu diuji.

## Dokumentasi dan pengumpulan

- [Panduan menjalankan proyek](docs/how_to_run.md)
- [Materi poster dan presentasi](docs/poster_dan_ppt.md)
- [Kerangka laporan IEEE](docs/outline_laporan_ieee.md)
- [Pernyataan anti-plagiarisme](docs/pernyataan_anti_plagiarisme.md)

Git mengabaikan dataset, hasil eksperimen, checkpoint, dan paket kode Colab. Saat menyiapkan pengumpulan Edlink, sertakan artefak yang diminta secara terpisah dari source code.

