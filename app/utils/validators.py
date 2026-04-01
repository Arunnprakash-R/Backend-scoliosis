from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.core.exceptions import FileValidationError

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def validate_image_file(path: Path, max_size_mb: int) -> None:
    if path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise FileValidationError("Only JPG, PNG, WEBP, and BMP images are supported")

    if path.stat().st_size > max_size_mb * 1024 * 1024:
        raise FileValidationError(f"File exceeds {max_size_mb} MB limit")

    try:
        with Image.open(path) as image:
            image.verify()
    except Exception as exc:  # noqa: BLE001
        raise FileValidationError("Uploaded file is not a valid image") from exc
