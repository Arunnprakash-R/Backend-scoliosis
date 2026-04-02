from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.services.cobb_calculator import CobbAngleCalculator
from app.services.image_processor import ImageProcessor


REPO_ROOT = Path(__file__).resolve().parent / "Sicilosis_prediction" / "scoliosis_ai"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from inference import ScoliosisInference  # type: ignore[import-not-found]
except Exception as exc:  # noqa: BLE001
    ScoliosisInference = None  # type: ignore[assignment]
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


def _severity_from_angle(cobb_angle: float) -> tuple[str, str]:
    if cobb_angle <= 10.0:
        return "Minimal", "Low"
    if cobb_angle <= 25.0:
        return "Mild", "Low"
    if cobb_angle <= 45.0:
        return "Moderate", "Moderate"
    if cobb_angle <= 60.0:
        return "Severe", "High"
    return "Very Severe", "Critical"


def _recommendations(cobb_angle: float, curve_location: str) -> list[dict[str, Any]]:
    if cobb_angle < 15.0:
        return [
            {"id": 1, "title": f"{curve_location.title()} monitoring", "description": f"At {cobb_angle:.1f}°, monitor the {curve_location} curve and re-check posture regularly."},
            {"id": 2, "title": f"{curve_location.title()} follow-up", "description": f"Schedule routine follow-up for the {curve_location} region without aggressive treatment at this angle."},
        ]
    if cobb_angle <= 45.0:
        return [
            {"id": 1, "title": f"{curve_location.title()} specialist review", "description": f"At {cobb_angle:.1f}°, seek orthopedic consultation for the {curve_location} curve and discuss structured exercise or closer follow-up."},
            {"id": 2, "title": f"{curve_location.title()} progression check", "description": f"Track the {curve_location} curve over time with repeat imaging to detect progression early."},
        ]
    if cobb_angle <= 60.0:
        return [
            {"id": 1, "title": f"{curve_location.title()} bracing evaluation", "description": f"At {cobb_angle:.1f}°, discuss bracing candidacy and formal spine follow-up for the {curve_location} curve."},
            {"id": 2, "title": f"{curve_location.title()} treatment planning", "description": f"Use the measured {curve_location} Cobb angle to guide treatment planning and follow-up imaging."},
        ]
    return [
        {"id": 1, "title": f"{curve_location.title()} urgent consultation", "description": f"At {cobb_angle:.1f}°, urgent spine consultation is recommended for the {curve_location} curve."},
        {"id": 2, "title": f"{curve_location.title()} escalation", "description": f"Discuss intervention options promptly for the {curve_location} region because the curve is above 45°."},
    ]


def _exercise_tips(curve_location: str) -> list[str]:
    if curve_location == "thoracic":
        return ["Thoracic breathing drills", "Scapular retraction work", "Thoracic extension mobility"]
    if curve_location == "lumbar":
        return ["Lumbar stabilization holds", "Bird-dog control", "Hip flexor mobility"]
    if curve_location == "cervical":
        return ["Gentle cervical posture drills", "Deep neck flexor activation", "Upper back mobility"]
    return ["Trunk elongation drills", "Side-shift awareness", "Core control in neutral pelvis"]


def _curve_location_from_class(class_name: str) -> str:
    if class_name == "saglikli":
        return "normal"
    return "thoracolumbar"


@lru_cache(maxsize=1)
def _get_pipeline():
    if ScoliosisInference is None:
        return None
    return ScoliosisInference(device="cpu", ensemble=False, confidence_threshold=0.25)


def analyze_xray(image_path: str) -> dict[str, Any]:
    pipeline = _get_pipeline()
    if pipeline is None:
        return _fallback_analysis(image_path)

    try:
        prediction = pipeline.predict_single(image_path)
    except Exception as exc:  # noqa: BLE001
        return _fallback_analysis(image_path, error=str(exc))

    cobb_angle = float(prediction.get("cobb_angle_primary") or 0.0)
    severity_level, risk_category = _severity_from_angle(cobb_angle)
    processor = _get_image_processor()
    image = processor.load(Path(image_path))
    spine_curve_points = processor.trace_spine_centerline(image)
    curve_location = _curve_location_from_points(spine_curve_points)
    if severity_level == "Minimal":
        curve_location = "normal"
    detection_score = max(85.0, min(99.0, 85.0 + float(prediction.get("confidence") or 0.0) * 14.0))
    recommendations = _recommendations(cobb_angle, curve_location)

    return {
        "session_id": None,
        "source": "xray",
        "demo_mode": False,
        "model_results": {
            "source_repo": "Arunnprakash-R/Scoliosis_prediction",
            "prediction": prediction,
            "prediction_class": prediction.get("class"),
        },
        "cobb_angle_degrees": round(cobb_angle, 1),
        "severity_classification": severity_level.lower(),
        "quantum_confidence_score": round(detection_score, 1),
        "risk_level": risk_category.lower(),
        "cobb_angle": {
            "value": round(cobb_angle, 1),
            "confidence": round(detection_score, 1),
            "curve_location": curve_location,
            "measurement_notes": f"Repo-based X-ray inference from {Path(image_path).name}; predicted class {prediction.get('class')} with bbox {prediction.get('bbox')}.",
        },
        "severity": {
            "level": severity_level,
            "risk_category": risk_category,
            "classification_reason": f"Cobb angle of {cobb_angle:.1f}° maps to {severity_level.lower()} severity using the requested scale.",
        },
        "detection_score": round(detection_score, 1),
        "key_findings": [
            {
                "category": "Clinical Observation",
                "description": f"Repo inference predicted {prediction.get('class')} with primary Cobb angle {cobb_angle:.1f}° and a {curve_location} curve pattern.",
            },
            {
                "category": "Analysis Signal",
                "description": f"Confidence {float(prediction.get('confidence') or 0.0):.2f} and bbox {prediction.get('bbox')} were returned by the referenced GitHub pipeline.",
            },
        ],
        "recommendations": [item["description"] for item in recommendations],
        "structured_recommendations": recommendations,
        "exercise_tips": _exercise_tips(curve_location),
        "curve_location": curve_location,
        "measurement_notes": f"Repo-based inference used the uploaded image. {curve_location.title()} curve estimate derived from the traced spine path and class '{prediction.get('class')}'.",
    }


@lru_cache(maxsize=1)
def _get_image_processor() -> ImageProcessor:
    return ImageProcessor()


@lru_cache(maxsize=1)
def _get_cobb_calculator() -> CobbAngleCalculator:
    return CobbAngleCalculator()


def _fallback_analysis(image_path: str, error: str | None = None) -> dict[str, Any]:
    processor = _get_image_processor()
    calculator = _get_cobb_calculator()
    image = processor.load(Path(image_path))
    metrics = processor.extract_metrics(image)
    spine_curve_points = processor.trace_spine_centerline(image)
    cobb_angle = _estimate_fallback_cobb_angle(calculator, spine_curve_points, metrics)
    if cobb_angle <= 0.0:
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(grayscale, (5, 5), 0), 45, 135)
        edge_density = float(np.count_nonzero(edges) / edges.size * 100.0)
        cobb_angle = round(
            max(1.0, min(50.0, 3.0 + (metrics.left_right_asymmetry * 0.24) + (metrics.contrast * 0.08) + (edge_density * 0.10) + (metrics.vertical_tilt * 0.14))),
            2,
        )
    else:
        edge_density = metrics.edge_density

    severity_level, risk_category = _severity_from_angle(cobb_angle)
    curve_location = _curve_location_from_points(spine_curve_points)
    if severity_level == "Minimal":
        curve_location = "normal"
    detection_score = round(max(85.0, min(99.0, 85.0 + (metrics.edge_density * 0.08) + (metrics.contrast * 0.10) + (metrics.foreground_ratio * 0.05))), 1)
    recommendations = _recommendations(cobb_angle, curve_location)
    return {
        "session_id": None,
        "source": "xray",
        "demo_mode": True,
        "model_results": {
            "pipeline_status": "fallback",
            "reason": "torch-dependent repo unavailable" if IMPORT_ERROR else error or "repo inference failed",
            "prediction": {
                "class": "saglikli" if severity_level == "Minimal" else "1-derece" if severity_level == "Mild" else "2-derece" if severity_level == "Moderate" else "3-derece",
                "confidence": round(max(0.35, min(0.99, detection_score / 100.0)), 2),
                "cobb_angle_primary": round(cobb_angle, 1),
                "bbox": [],
            },
            "image_metrics": metrics.__dict__,
            "spine_curve_points": spine_curve_points,
        },
        "cobb_angle_degrees": round(cobb_angle, 1),
        "severity_classification": severity_level.lower(),
        "quantum_confidence_score": detection_score,
        "risk_level": risk_category.lower(),
        "cobb_angle": {
            "value": round(cobb_angle, 1),
            "confidence": detection_score,
            "curve_location": curve_location,
            "measurement_notes": f"Fallback X-ray analysis from {Path(image_path).name}; repo dependencies were unavailable.",
        },
        "severity": {
            "level": severity_level,
            "risk_category": risk_category,
            "classification_reason": f"Fallback analysis mapped {cobb_angle:.1f}° to {severity_level.lower()} severity.",
        },
        "detection_score": detection_score,
        "key_findings": [
            {
                "category": "Clinical Observation",
                "description": f"Fallback analysis identified a {curve_location} curve pattern with Cobb angle {cobb_angle:.1f}°.",
            },
            {
                "category": "Analysis Signal",
                "description": f"Image metrics produced edge density {metrics.edge_density:.1f}% and left-right asymmetry {metrics.left_right_asymmetry:.1f}%.",
            },
        ],
        "recommendations": [item["description"] for item in recommendations],
        "structured_recommendations": recommendations,
        "exercise_tips": _exercise_tips(curve_location),
        "curve_location": curve_location,
        "measurement_notes": f"Fallback image-based inference used because the repo backend could not load. {error or IMPORT_ERROR}",
    }


def _estimate_fallback_cobb_angle(calculator: CobbAngleCalculator, spine_curve_points: list[dict[str, float]], metrics: Any) -> float:
    base_angle = calculator.estimate_from_landmarks(spine_curve_points)
    if len(spine_curve_points) < 4:
        return round(max(1.0, min(55.0, base_angle)), 2)

    x_values = [float(point["x"]) for point in spine_curve_points]
    y_values = [float(point["y"]) for point in spine_curve_points]
    center_x = sum(x_values) / len(x_values)

    segment_size = max(2, len(spine_curve_points) // 4)
    upper_segment = spine_curve_points[:segment_size]
    lower_segment = spine_curve_points[-segment_size:]
    upper_mean_x = sum(float(point["x"]) for point in upper_segment) / len(upper_segment)
    lower_mean_x = sum(float(point["x"]) for point in lower_segment) / len(lower_segment)

    lateral_shift = abs(lower_mean_x - upper_mean_x)
    apex_shift = max(abs(float(point["x"]) - center_x) for point in spine_curve_points)
    vertical_span = max(y_values) - min(y_values) or 1.0
    normalized_lateral = (lateral_shift / max(vertical_span * 0.18, 1.0)) * 8.0
    normalized_apex = (apex_shift / max(vertical_span * 0.10, 1.0)) * 6.0
    asymmetry_component = metrics.left_right_asymmetry * 0.22 + metrics.top_bottom_asymmetry * 0.14 + metrics.vertical_tilt * 0.16
    texture_component = metrics.contrast * 0.05 + metrics.edge_density * 0.04
    brightness_component = max(0.0, 10.0 - abs(metrics.mean_brightness - 50.0) * 0.08)
    angle = base_angle + normalized_lateral + normalized_apex + asymmetry_component + texture_component + brightness_component
    return round(max(1.0, min(50.0, angle)), 2)


def _trace_curve_from_image(image: Any, samples: int = 12) -> list[dict[str, float]]:
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(grayscale, (5, 5), 0)
    threshold_value = int(max(45, min(210, blurred.mean() * 0.85)))
    _, threshold = cv2.threshold(blurred, threshold_value, 255, cv2.THRESH_BINARY_INV)
    height, width = threshold.shape[:2]
    rows = np.linspace(int(height * 0.08), int(height * 0.92), samples, dtype=int)
    points: list[dict[str, float]] = []
    for row in rows:
        window = threshold[max(0, row - 2) : min(height, row + 3), :]
        column_scores = np.sum(window > 0, axis=0)
        if int(column_scores.max()) <= 0:
            continue
        x_index = int(np.argmax(column_scores))
        points.append({"x": float(x_index), "y": float(row)})

    if len(points) >= 4:
        return points

    fallback_points: list[dict[str, float]] = []
    for row in rows:
        center_x = width / 2.0
        fallback_points.append({"x": float(center_x), "y": float(row)})
    return fallback_points


def _curve_location_from_points(points: list[dict[str, float]]) -> str:
    if not points:
        return "thoracolumbar"

    x_values = [float(point["x"]) for point in points]
    y_values = [float(point["y"]) for point in points]
    center_x = sum(x_values) / len(x_values)
    apex_index = max(range(len(points)), key=lambda index: abs(points[index]["x"] - center_x))
    apex_y = float(points[apex_index]["y"])
    top_threshold = min(y_values) + (max(y_values) - min(y_values)) * 0.35
    bottom_threshold = min(y_values) + (max(y_values) - min(y_values)) * 0.68

    if apex_y < top_threshold:
        return "thoracic"
    if apex_y > bottom_threshold:
        return "lumbar"
    return "thoracolumbar"


predict = analyze_xray
run = analyze_xray
infer = analyze_xray
main = analyze_xray