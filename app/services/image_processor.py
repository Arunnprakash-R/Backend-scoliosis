from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ProcessedImage:
    image: np.ndarray
    width: int
    height: int


class ImageProcessor:
    def load(self, path: Path) -> np.ndarray:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unable to read image: {path}")
        return image

    def correct_orientation(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        if height > width * 1.2:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        return image

    def enhance(self, image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        merged = cv2.merge((l_channel, a_channel, b_channel))
        sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), -1, sharpen_kernel)

    def resize(self, image: np.ndarray, size: tuple[int, int] = (1024, 1024)) -> np.ndarray:
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    def preprocess_backphoto(self, path: Path) -> ProcessedImage:
        image = self.load(path)
        image = self.correct_orientation(image)
        image = self.enhance(image)
        image = self.resize(image, (1024, 1024))
        height, width = image.shape[:2]
        return ProcessedImage(image=image, width=width, height=height)
