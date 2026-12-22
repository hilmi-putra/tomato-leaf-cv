"""Local JSON adapter for the Next.js analysis route."""
import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

from src.config import BLUR_LAPLACIAN_THRESHOLD, MIN_GREEN_RATIO_ADVISORY, MIN_IMAGE_DIM
from src.inference import SafeLeafClassifier


def analyze(model, encoded, single):
    try:
        with Image.open(io.BytesIO(base64.b64decode(encoded)),
                        formats=["JPEG", "PNG", "WEBP", "BMP"]) as image:
            if image.width * image.height > 16_000_000:
                return {"error": "Resize this image to 16 megapixels or less."}
            if min(image.size) < MIN_IMAGE_DIM:
                return {"error": f"Each side must be at least {MIN_IMAGE_DIM} pixels."}
            rgb = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        return {"error": "Choose a readable JPEG, PNG, WebP or BMP file."}

    result = model.predict(rgb, with_gradcam=single)
    if not result.ok:
        return {"error": "Could not process this image."}
    quality = result.quality
    notes = []
    if quality["blur_score"] < BLUR_LAPLACIAN_THRESHOLD:
        notes.append("The photo may be blurry. Try a sharper shot.")
    if quality["green_ratio"] < MIN_GREEN_RATIO_ADVISORY:
        notes.append("Very little green detected. Check that the leaf fills the frame.")
    overlay = None
    if result.gradcam_overlay is not None:
        preview = Image.fromarray(result.gradcam_overlay)
        preview.thumbnail((960, 960))
        buffer = io.BytesIO()
        preview.save(buffer, "JPEG", quality=90)
        overlay = base64.b64encode(buffer.getvalue()).decode()
    return dict(scores=result.probabilities, margin=result.top2_margin, notes=notes,
                uncertain=result.is_uncertain, quality=quality, overlay=overlay)


if __name__ == "__main__":
    classifier = SafeLeafClassifier(Path(sys.argv[1]))
    images = json.load(sys.stdin)
    print(json.dumps([analyze(classifier, item, len(images) == 1)
                      for item in images], default=float))
