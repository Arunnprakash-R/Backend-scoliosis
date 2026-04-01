from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile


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
