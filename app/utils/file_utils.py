from __future__ import annotations

import base64
import io
import shutil
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile
from PIL import Image


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_temp_file_path(directory: Path, filename: str | None = None) -> Path:
    ensure_directory(directory)
    suffix = Path(filename or "upload.bin").suffix.lower() or ".bin"
    return directory / f"{uuid4().hex}{suffix}"


async def save_upload_file(upload: UploadFile, destination: Path) -> Path:
    ensure_directory(destination.parent)
    with destination.open("wb") as buffer:
        shutil.copyfileobj(upload.file, buffer)
    return destination


def safe_delete(path: Path) -> None:
    try:
        if path.exists() and path.is_file():
            path.unlink(missing_ok=True)
    except OSError:
        pass


def build_image_preview_data_url(path: Path, *, max_size: tuple[int, int] = (640, 640)) -> str | None:
    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail(max_size)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=82, optimize=True)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return None
