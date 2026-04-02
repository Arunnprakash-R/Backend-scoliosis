from __future__ import annotations

from dataclasses import dataclass
from math import atan, degrees
from statistics import median
from typing import Iterable


@dataclass(frozen=True)
class Point:
    x: float
    y: float


class CobbAngleCalculator:
    def angle_between_lines(self, line_a: tuple[Point, Point], line_b: tuple[Point, Point]) -> float:
        slope_a = self._slope(line_a[0], line_a[1])
        slope_b = self._slope(line_b[0], line_b[1])

        if slope_a == slope_b:
            return 0.0

        angle_a = 90.0 if slope_a == float("inf") else degrees(atan(slope_a))
        angle_b = 90.0 if slope_b == float("inf") else degrees(atan(slope_b))
        angle = abs(angle_b - angle_a)
        angle = angle % 180.0
        if angle > 90.0:
            angle = 180.0 - angle
        return round(max(0.0, angle), 2)

    def estimate_from_landmarks(self, landmarks: Iterable[dict[str, float]]) -> float:
        points = [Point(float(item["x"]), float(item["y"])) for item in landmarks]
        if len(points) < 4:
            return 0.0

        candidate_angles: list[float] = []
        for split_ratio in (0.2, 0.25, 0.33, 0.4, 0.5):
            angle = self._segment_angle(points, split_ratio=split_ratio)
            if angle > 0.0:
                candidate_angles.append(angle)

        apex_angle = self._apex_angle(points)
        if apex_angle > 0.0:
            candidate_angles.append(apex_angle)

        x_values = [point.x for point in points]
        y_values = [point.y for point in points]
        center_x = sum(x_values) / len(x_values)
        vertical_span = max(y_values) - min(y_values) or 1.0
        curve_energy = sum(abs(x_values[index] - x_values[index - 1]) for index in range(1, len(x_values)))
        direction_changes = sum(
            1
            for index in range(2, len(x_values))
            if (x_values[index] - x_values[index - 1]) * (x_values[index - 1] - x_values[index - 2]) < 0
        )

        if candidate_angles:
            central_angle = float(median(candidate_angles))
            strongest_angle = max(candidate_angles)
            spread = max(candidate_angles) - min(candidate_angles)
            apex_shift = max(abs(point.x - center_x) for point in points)
            curvature_boost = (curve_energy / max(vertical_span, 1.0)) * 3.0
            apex_boost = (apex_shift / max(vertical_span * 0.12, 1.0)) * 1.5
            direction_boost = direction_changes * 0.8
            stabilized = (central_angle * 0.65) + (strongest_angle * 0.35) + min(4.0, spread * 0.12) + curvature_boost + apex_boost + direction_boost
            return round(max(0.5, min(65.0, stabilized)), 2)

        top_offset = abs(points[0].x - center_x)
        bottom_offset = abs(points[-1].x - center_x)
        apex_offset = max(abs(point.x - center_x) for point in points)
        fallback_angle = (top_offset + bottom_offset) * 0.10 + apex_offset * 0.16 + (curve_energy / vertical_span) * 2.5 + direction_changes * 0.9
        return round(max(0.5, min(55.0, fallback_angle)), 2)

    def _segment_angle(self, points: list[Point], *, split_ratio: float) -> float:
        split_index = max(2, min(len(points) - 2, int(round(len(points) * split_ratio))))
        upper_segment = self._select_end_segment(points[:split_index + 1], from_top=True, size=max(2, split_index // 2))
        lower_segment = self._select_end_segment(points[split_index - 1 :], from_top=False, size=max(2, (len(points) - split_index) // 2 or 2))
        if len(upper_segment) < 2 or len(lower_segment) < 2:
            return 0.0
        upper_line = self._fit_line(upper_segment)
        lower_line = self._fit_line(lower_segment)
        return self.angle_between_lines(upper_line, lower_line)

    def _apex_angle(self, points: list[Point]) -> float:
        if len(points) < 4:
            return 0.0

        x_values = [point.x for point in points]
        center_x = sum(x_values) / len(x_values)
        apex_index = max(range(len(points)), key=lambda index: abs(points[index].x - center_x))
        if apex_index < 1 or apex_index > len(points) - 2:
            return 0.0

        window = max(2, len(points) // 4)
        upper_start = max(0, apex_index - window)
        upper_end = apex_index + 1
        lower_start = apex_index
        lower_end = min(len(points), apex_index + window + 1)
        upper_segment = points[upper_start:upper_end]
        lower_segment = points[lower_start:lower_end]
        if len(upper_segment) < 2 or len(lower_segment) < 2:
            return 0.0

        upper_line = self._fit_line(upper_segment)
        lower_line = self._fit_line(lower_segment)
        return self.angle_between_lines(upper_line, lower_line)

    def _select_end_segment(self, points: list[Point], *, from_top: bool, size: int) -> list[Point]:
        if len(points) <= size:
            return points

        ordered = points if from_top else list(reversed(points))
        selected = ordered[:size]
        return selected if from_top else list(reversed(selected))

    def _fit_line(self, points: list[Point]) -> tuple[Point, Point]:
        if len(points) < 2:
            point = points[0]
            return point, point

        mean_x = sum(point.x for point in points) / len(points)
        mean_y = sum(point.y for point in points) / len(points)
        variance_x = sum((point.x - mean_x) ** 2 for point in points)

        if variance_x == 0.0:
            return points[0], points[-1]

        covariance_xy = sum((point.x - mean_x) * (point.y - mean_y) for point in points)
        slope = covariance_xy / variance_x
        start_x = points[0].x
        end_x = points[-1].x
        start_y = mean_y + slope * (start_x - mean_x)
        end_y = mean_y + slope * (end_x - mean_x)
        return Point(start_x, start_y), Point(end_x, end_y)

    def _slope(self, point_a: Point, point_b: Point) -> float:
        delta_x = point_b.x - point_a.x
        if delta_x == 0:
            return float("inf")
        return (point_b.y - point_a.y) / delta_x
