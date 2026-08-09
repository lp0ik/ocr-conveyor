import os
import tempfile
from pathlib import Path

import cv2


def preprocess_image(image_path: str) -> str:
    """Preprocess a raster image for OCR and return a temporary file path."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Sharpening, based on the original prototype.
    blurred = cv2.GaussianBlur(gray, (0, 0), 3)
    sharpened = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)

    # Adaptive thresholding for scanned document images.
    thresholded = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        15,
    )

    temp_dir = tempfile.gettempdir()
    output = Path(temp_dir) / f"scientific_doc_preprocessed_{Path(image_path).name}"

    if not cv2.imwrite(str(output), thresholded):
        raise RuntimeError(f"Unable to write preprocessed image: {output}")

    return str(output)


def is_raster_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in {".png", ".jpg", ".jpeg"}
