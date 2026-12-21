"""Aplikasi demo Streamlit: Klasifikasi Penyakit Daun Tomat + Grad-CAM + Ekspor CSV."""

import io
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.config import (
    CONFIDENCE_THRESHOLD,
    MARGIN_THRESHOLD,
    OUTPUTS_DIR,
)
from src.inference import SafeLeafClassifier
from src.utils import load_json, pretty_label

st.set_page_config(
    page_title="Applied AI — Klasifikasi Penyakit Daun Tomat",
    page_icon="🍅",
    layout="wide",
)


def find_checkpoints(outputs_dir: Path) -> list[Path]:
    if not outputs_dir.exists():
        return []
    return sorted(outputs_dir.rglob("best_model.pt"))


@st.cache_resource(show_spinner="Memuat model ke memori...")
def load_classifier(ckpt_path: str) -> SafeLeafClassifier:
    return SafeLeafClassifier(Path(ckpt_path))


def safe_open_image(uploaded_file) -> tuple[Optional[Image.Image], Optional[str]]:
    try:
        data = uploaded_file.getvalue()
        if not data:
            return None, "File kosong (0 byte)."
        img = Image.open(io.BytesIO(data))
        img.load()
        return img, None
    except UnidentifiedImageError:
        return None, "Format file bukan gambar valid (gunakan JPG, PNG, BMP, atau WEBP)."
    except Exception as exc:
        return None, f"File gambar rusak atau gagal dibuka: {exc}"


st.title("🍅 Klasifikasi Penyakit Daun Tomat (Transfer Learning + Grad-CAM)")
st.caption(
    "Tugas Besar Applied AI — Opsi A | PyTorch · OpenCV · Grad-CAM · Streamlit "
    "| Dilengkapi validasi input & deteksi risiko Out-of-Distribution (OOD)"
)

with st.sidebar:
    st.header("⚙️ Pengaturan Model")
    ckpts = find_checkpoints(OUTPUTS_DIR)
    ckpt_options = [str(p) for p in ckpts]
    selected_ckpt = st.selectbox(
        "Pilih Checkpoint (.pt)",
        options=ckpt_options if ckpt_options else ["(Belum ada checkpoint di outputs/)"],
    )
    manual_ckpt = st.text_input(
        "Atau path manual checkpoint",
        value="",
        placeholder="outputs/effnetb0_tuned/best_model.pt",
    )
    active_ckpt = manual_ckpt.strip() or (selected_ckpt if ckpt_options else "")

    st.divider()
    st.subheader("Pengaman Prediksi (OOD Guard)")
    conf_thr = st.slider("Ambang batas Confidence", 0.30, 0.95, CONFIDENCE_THRESHOLD, 0.05)
    margin_thr = st.slider("Ambang selisih Top-1 vs Top-2", 0.05, 0.50, MARGIN_THRESHOLD, 0.05)
    cam_alpha = st.slider("Transparansi Heatmap Grad-CAM", 0.15, 0.80, 0.45, 0.05)

classifier: Optional[SafeLeafClassifier] = None
if active_ckpt and Path(active_ckpt).is_file():
    try:
        classifier = load_classifier(active_ckpt)
        st.sidebar.success(
            f"Model aktif: `{classifier.model_name}`\n\n"
            f"Kelas: {len(classifier.classes)} | Device: `{classifier.device}`"
        )
    except Exception as exc:
        st.sidebar.error(f"Gagal memuat checkpoint: {exc}")
else:
    st.warning(
        "Checkpoint `best_model.pt` belum ditemukan. Latih model terlebih dahulu dengan "
        "`python -m src.train ...` atau masukkan path checkpoint valid di sidebar."
    )

tab_single, tab_batch, tab_exp = st.tabs(
    ["🔍 Prediksi Tunggal + Grad-CAM", "📦 Batch Test & Ekspor CSV", "📊 Ringkasan Eksperimen"]
)

with tab_single:
    uploaded = st.file_uploader(
        "Unggah citra daun tomat (JPG/PNG/BMP/WEBP)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="single_uploader",
    )
    if uploaded is not None:
        img, err = safe_open_image(uploaded)
        if err:
            st.error(err)
        elif classifier is None:
            st.image(img, caption="Citra diunggah (model belum dimuat)", width=350)
        else:
            with st.spinner("Menjalankan inferensi & Grad-CAM..."):
                res = classifier.predict(
                    img,
                    with_gradcam=True,
                    conf_threshold=conf_thr,
                    margin_threshold=margin_thr,
                    alpha=cam_alpha,
                )

            if not res.ok:
                st.error(res.error_message)
            else:
                if res.is_uncertain:
                    st.warning(
                        "⚠️ **Prediksi Tidak Pasti / Berpotensi di Luar Domain Dataset.** "
                        "Lihat catatan peringatan di bawah sebelum mengambil keputusan."
                    )
                for w_msg in res.warnings:
                    st.info(f"ℹ️ {w_msg}")

                col_a, col_b, col_c = st.columns([1, 1, 1.1])
                with col_a:
                    st.image(img.convert("RGB"), caption="Citra Asli", use_container_width=True)
                with col_b:
                    st.image(
                        res.gradcam_overlay,
                        caption="Grad-CAM (Area Fokus Model)",
                        use_container_width=True,
                    )
                with col_c:
                    status = "Perlu Verifikasi Manual" if res.is_uncertain else "Yakin"
                    st.metric("Prediksi Utama", res.pred_display)
                    st.metric("Confidence", f"{res.confidence:.2%}", delta=f"Margin: {res.top2_margin:.2%}")
                    st.write(f"**Status:** {status}")
                    st.write(
                        f"**Kualitas Citra:** {int(res.quality['width'])}×{int(res.quality['height'])} px | "
                        f"Blur Score: `{res.quality['blur_score']:.1f}` | "
                        f"Rasio Hijau: `{res.quality['green_ratio']:.1%}`"
                    )

                    prob_df = pd.DataFrame(
                        [
                            {"Kelas": pretty_label(k).replace("Tomato — ", ""), "Probabilitas": v}
                            for k, v in res.probabilities.items()
                        ]
                    ).set_index("Kelas")
                    st.bar_chart(prob_df)

with tab_batch:
    st.markdown(
        "Unggah banyak gambar sekaligus untuk menghasilkan prediksi massal dan **ekspor ke CSV** "
        "(mendukung kebutuhan deliverable hasil klasifikasi data test)."
    )
    batch_files = st.file_uploader(
        "Unggah beberapa citra",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
        key="batch_uploader",
    )
    if batch_files and classifier is not None and st.button("🚀 Jalankan Batch Prediksi"):
        rows = []
        progress = st.progress(0)
        for idx, f in enumerate(batch_files):
            img, err = safe_open_image(f)
            if err:
                rows.append({"filename": f.name, "status": "ERROR", "pred_label": "-", "confidence": 0.0, "note": err})
            else:
                r = classifier.predict(
                    img,
                    with_gradcam=False,
                    conf_threshold=conf_thr,
                    margin_threshold=margin_thr,
                )
                if not r.ok:
                    rows.append(
                        {"filename": f.name, "status": "INVALID", "pred_label": "-", "confidence": 0.0, "note": r.error_message}
                    )
                else:
                    rows.append(
                        {
                            "filename": f.name,
                            "status": "UNCERTAIN" if r.is_uncertain else "OK",
                            "pred_label": r.pred_label,
                            "confidence": round(r.confidence, 5),
                            "top2_margin": round(r.top2_margin, 5),
                            "blur_score": round(r.quality.get("blur_score", 0.0), 2),
                            "note": "; ".join(r.warnings),
                        }
                    )
            progress.progress((idx + 1) / len(batch_files))

        df_out = pd.DataFrame(rows)
        st.dataframe(df_out, use_container_width=True)
        csv_bytes = df_out.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Hasil Prediksi (CSV)",
            data=csv_bytes,
            file_name="batch_predictions.csv",
            mime="text/csv",
        )

    existing_eval_csv = sorted(OUTPUTS_DIR.rglob("test_predictions.csv")) if OUTPUTS_DIR.exists() else []
    if existing_eval_csv:
        st.divider()
        st.subheader("Unduh Output Evaluasi Test Set Tersimpan")
        for csv_path in existing_eval_csv:
            st.download_button(
                label=f"⬇️ {csv_path.relative_to(OUTPUTS_DIR)}",
                data=csv_path.read_bytes(),
                file_name=f"{csv_path.parent.name}_test_predictions.csv",
                mime="text/csv",
                key=str(csv_path),
            )

with tab_exp:
    st.subheader("Perbandingan Metrik Eksperimen (dari `metrics.json`)")
    metric_files = sorted(OUTPUTS_DIR.rglob("metrics.json")) if OUTPUTS_DIR.exists() else []
    if not metric_files:
        st.info("Belum ada file `metrics.json`. Jalankan `python -m src.eval` setelah training selesai.")
    else:
        records = []
        for mf in metric_files:
            m = load_json(mf)
            records.append(
                {
                    "Run": mf.parent.name,
                    "Model": m.get("model_name"),
                    "Test N": m.get("num_test_samples"),
                    "Accuracy": round(m.get("accuracy", 0.0), 4),
                    "Macro F1": round(m.get("macro_f1", 0.0), 4),
                    "Weighted F1": round(m.get("weighted_f1", 0.0), 4),
                    "Error Count": m.get("error_count"),
                }
            )
        st.dataframe(pd.DataFrame(records).sort_values("Macro F1", ascending=False), use_container_width=True)

        cm_images = sorted(OUTPUTS_DIR.rglob("confusion_matrix.png"))
        if cm_images:
            cols = st.columns(min(2, len(cm_images)))
            for i, p in enumerate(cm_images):
                cols[i % len(cols)].image(str(p), caption=str(p.parent.name), use_container_width=True)
