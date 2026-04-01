from __future__ import annotations

from dataclasses import dataclass
from math import atan, degrees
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
        return round(abs(angle_b - angle_a), 2)

    def estimate_from_landmarks(self, landmarks: Iterable[dict[str, float]]) -> float:
        points = [Point(float(item["x"]), float(item["y"])) for item in landmarks]
        if len(points) < 4:
            return 0.0

        upper_line = (points[0], points[1])
        lower_line = (points[-2], points[-1])
        return self.angle_between_lines(upper_line, lower_line)

    def _slope(self, point_a: Point, point_b: Point) -> float:
        delta_x = point_b.x - point_a.x
        if delta_x == 0:
            return float("inf")
        return (point_b.y - point_a.y) / delta_x
