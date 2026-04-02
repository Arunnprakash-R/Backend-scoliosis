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


@dataclass(frozen=True)
class ImageMetrics:
    mean_brightness: float
    contrast: float
    edge_density: float
    left_right_asymmetry: float
    top_bottom_asymmetry: float
    vertical_tilt: float
    foreground_ratio: float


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

    def extract_metrics(self, image: np.ndarray) -> ImageMetrics:
        resized = self.resize(image, (512, 512))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        mean_brightness = float(np.mean(gray) / 255.0 * 100.0)
        contrast = float(np.std(gray) / 255.0 * 100.0)

        edges = cv2.Canny(blurred, 40, 120)
        edge_density = float(np.count_nonzero(edges) / edges.size * 100.0)

        vertical_projection = np.mean(gray, axis=0)
        horizontal_projection = np.mean(gray, axis=1)
        left_half = np.mean(gray[:, : gray.shape[1] // 2])
        right_half = np.mean(gray[:, gray.shape[1] // 2 :])
        top_half = np.mean(gray[: gray.shape[0] // 2, :])
        bottom_half = np.mean(gray[gray.shape[0] // 2 :, :])

        left_right_asymmetry = float(abs(left_half - right_half) / 255.0 * 100.0)
        top_bottom_asymmetry = float(abs(top_half - bottom_half) / 255.0 * 100.0)

        threshold_value = int(np.clip(np.mean(gray) * 0.9, 40, 210))
        _, threshold = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY_INV)
        foreground_ratio = float(np.count_nonzero(threshold) / threshold.size * 100.0)

        vertical_mass = np.sum(vertical_projection)
        if vertical_mass > 0:
            weighted_x = float(np.dot(np.arange(vertical_projection.size), vertical_projection) / vertical_mass)
            center_x = (vertical_projection.size - 1) / 2.0
            vertical_tilt = float(abs(weighted_x - center_x) / max(center_x, 1.0) * 100.0)
        else:
            vertical_tilt = 0.0

        return ImageMetrics(
            mean_brightness=round(max(0.0, min(mean_brightness, 100.0)), 2),
            contrast=round(max(0.0, min(contrast, 100.0)), 2),
            edge_density=round(max(0.0, min(edge_density, 100.0)), 2),
            left_right_asymmetry=round(max(0.0, min(left_right_asymmetry, 100.0)), 2),
            top_bottom_asymmetry=round(max(0.0, min(top_bottom_asymmetry, 100.0)), 2),
            vertical_tilt=round(max(0.0, min(vertical_tilt, 100.0)), 2),
            foreground_ratio=round(max(0.0, min(foreground_ratio, 100.0)), 2),
        )

    def trace_spine_centerline(self, image: np.ndarray, samples: int = 12) -> list[dict[str, float]]:
        resized = self.resize(image, (512, 512))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        gray = cv2.equalizeHist(gray)

        height, width = gray.shape[:2]
        band_width = max(int(width * 0.14), 36)
        row_step = max(1, int(height / max(samples, 1)))
        rows = np.linspace(int(height * 0.08), int(height * 0.92), samples, dtype=int)
        candidates: list[list[dict[str, float]]] = []
        for response in (gray, 255 - gray):
            candidates.append(self._trace_response_path(response, rows, band_width=band_width, row_step=row_step))

            flipped = cv2.flip(response, 0)
            flipped_rows = np.array([height - 1 - int(row) for row in rows[::-1]], dtype=int)
            flipped_path = self._trace_response_path(flipped, flipped_rows, band_width=band_width, row_step=row_step)
            if flipped_path:
                candidates.append([
                    {"x": point["x"], "y": float(height - 1 - point["y"])}
                    for point in reversed(flipped_path)
                ])

        chosen_path = max(candidates, key=self._path_score) if candidates else []

        if len(chosen_path) < 4:
            midpoint = float(width / 2.0)
            return [
                {"x": midpoint - 2.0, "y": float(height * 0.1)},
                {"x": midpoint - 1.0, "y": float(height * 0.35)},
                {"x": midpoint + 1.0, "y": float(height * 0.65)},
                {"x": midpoint + 2.0, "y": float(height * 0.9)},
            ]

        smoothed_points: list[dict[str, float]] = []
        for index, point in enumerate(chosen_path):
            window = chosen_path[max(0, index - 1) : min(len(chosen_path), index + 2)]
            smooth_x = sum(item["x"] for item in window) / len(window)
            smoothed_points.append({"x": round(float(smooth_x), 2), "y": round(float(point["y"]), 2)})
        return smoothed_points

    def _trace_response_path(self, response: np.ndarray, rows: np.ndarray, *, band_width: int, row_step: int) -> list[dict[str, float]]:
        height, width = response.shape[:2]
        top_band = response[: max(24, int(height * 0.18)), :]
        column_profile = np.mean(top_band, axis=0)
        center_x = int(np.argmax(column_profile))
        center_x = int(np.clip(center_x, int(width * 0.20), int(width * 0.80)))

        points: list[dict[str, float]] = []
        previous_x = center_x
        for row in rows:
            band_y1 = max(row - row_step, 0)
            band_y2 = min(row + row_step + 1, height)
            band = response[band_y1:band_y2, :]
            if band.size == 0:
                continue

            band_profile = np.mean(band, axis=0).astype(np.float32)
            start_x = max(previous_x - band_width, 0)
            end_x = min(previous_x + band_width + 1, width)
            window_profile = band_profile[start_x:end_x]
            if window_profile.size == 0:
                continue

            search_x = np.arange(start_x, end_x, dtype=np.float32)
            continuity_penalty = np.abs(search_x - previous_x) * 0.14
            normalized = window_profile - float(window_profile.min())
            if float(normalized.sum()) <= 0.0:
                candidate_x = previous_x
            else:
                score = normalized - continuity_penalty
                candidate_x = int(round(float(search_x[int(np.argmax(score))])))

            x_index = int(round(previous_x * 0.30 + candidate_x * 0.70))
            x_index = int(np.clip(x_index, 0, width - 1))
            points.append({"x": float(x_index), "y": float(row)})
            previous_x = x_index

        return points

    def _path_score(self, points: list[dict[str, float]]) -> float:
        if len(points) < 2:
            return 0.0

        x_values = [point["x"] for point in points]
        y_values = [point["y"] for point in points]
        lateral_range = max(x_values) - min(x_values)
        lateral_variation = sum(abs(x_values[index] - x_values[index - 1]) for index in range(1, len(x_values)))
        vertical_span = max(y_values) - min(y_values) or 1.0
        direction_changes = sum(
            1
            for index in range(2, len(x_values))
            if (x_values[index] - x_values[index - 1]) * (x_values[index - 1] - x_values[index - 2]) < 0
        )
        center_x = sum(x_values) / len(x_values)
        apex_shift = max(abs(x_value - center_x) for x_value in x_values)
        return lateral_range * 0.8 + lateral_variation * 0.6 + vertical_span * 0.02 + direction_changes * 4.0 + apex_shift * 0.25
