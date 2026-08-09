from pathlib import Path

import cv2
import numpy as np

from app.preprocess import is_raster_image, preprocess_image


def test_is_raster_image():
    assert is_raster_image("paper.png")
    assert is_raster_image("scan.JPG")
    assert not is_raster_image("paper.pdf")


def test_preprocess_image(tmp_path):
    source = tmp_path / "scan.png"
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(source), image)

    result = Path(preprocess_image(str(source)))

    assert result.exists()
    assert result.suffix == ".png"

    result.unlink(missing_ok=True)
