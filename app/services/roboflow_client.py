from __future__ import annotations

import asyncio
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    InferenceHTTPClient = getattr(importlib.import_module("inference_sdk"), "InferenceHTTPClient")
except ImportError:  # pragma: no cover - optional in local dev environments
    InferenceHTTPClient = None  # type: ignore[assignment]
except Exception:  # noqa: BLE001 - optional dependency may be unavailable
    InferenceHTTPClient = None  # type: ignore[assignment]

from app.core.config import Settings
from app.core.exceptions import ModelUnavailableError
from app.services.image_processor import ImageProcessor
from app.services.cobb_calculator import CobbAngleCalculator


@dataclass
class ModelEnvelope:
    model_id: str
    model_type: str
    raw: dict[str, Any]
    label: str
    confidence: float


class RoboflowClient:
    def __init__(self, settings: Settings, image_processor: ImageProcessor | None = None) -> None:
        self.settings = settings
        self.image_processor = image_processor or ImageProcessor()
        self.cobb_calculator = CobbAngleCalculator()
        self._client: Any | None = None
        if settings.roboflow_api_key and InferenceHTTPClient is not None:
            self._client = InferenceHTTPClient(api_url=settings.roboflow_api_url, api_key=settings.roboflow_api_key)

    def _require_client(self) -> Any:
        if InferenceHTTPClient is None:
            raise ModelUnavailableError(
                "inference-sdk is not installed in this environment. Use Python 3.11+ or Docker Desktop to enable Roboflow inference."
            )
        if self._client is None:
            raise ModelUnavailableError(
                "ROBOFLOW_API_KEY is missing. Add it to .env to enable the three-model ensemble."
            )
        return self._client

    def _normalize_confidence(self, value: float | int | None) -> float:
        if value is None:
            return 0.0
        normalized = float(value)
        if normalized > 1.0:
            normalized = normalized / 100.0
        return max(0.0, min(normalized, 1.0))

    def _classification_label(self, raw: dict[str, Any]) -> tuple[str, float]:
        predictions = raw.get("predictions") or []
        if not predictions:
            return "unknown", 0.0
        top = max(predictions, key=lambda item: item.get("confidence", 0))
        return str(top.get("class") or top.get("label") or "unknown"), self._normalize_confidence(top.get("confidence"))

    def _detection_label(self, raw: dict[str, Any]) -> tuple[str, float]:
        predictions = raw.get("predictions") or []
        if not predictions:
            return "no_detection", 0.0
        top = max(predictions, key=lambda item: item.get("confidence", 0))
        label = str(top.get("class") or top.get("label") or "detected")
        return label, self._normalize_confidence(top.get("confidence"))

    def _keypoint_label(self, raw: dict[str, Any]) -> tuple[str, float, float]:
        predictions = raw.get("predictions") or []
        if not predictions:
            return "no_keypoints", 0.0, 0.0
        top = max(predictions, key=lambda item: item.get("confidence", 0))
        confidence = self._normalize_confidence(top.get("confidence"))
        keypoints = top.get("keypoints") or []
        asymmetry_score = self._calculate_asymmetry_from_keypoints(keypoints)
        return str(top.get("class") or top.get("label") or "keypoint_detected"), confidence, asymmetry_score

    def _calculate_asymmetry_from_keypoints(self, keypoints: list[dict[str, Any]]) -> float:
        if not keypoints:
            return 0.0
        x_values = [float(point.get("x", 0.0)) for point in keypoints]
        left = min(x_values)
        right = max(x_values)
        midpoint = (left + right) / 2 if right > left else right
        deviation = sum(abs(x - midpoint) for x in x_values) / max(len(x_values), 1)
        spread = max(right - left, 1.0)
        return round(max(0.0, min((deviation / spread) * 100.0, 100.0)), 2)

    async def _infer(self, image_path: Path, model_id: str) -> dict[str, Any]:
        client = self._require_client()
        return await asyncio.to_thread(client.infer, str(image_path), model_id=model_id)

    async def analyze_backphoto(self, image_path: Path) -> dict[str, Any]:
        preprocessed = self.image_processor.preprocess_backphoto(image_path)
        spine_curve_points = self.image_processor.trace_spine_centerline(preprocessed.image)
        shared_angle = self.cobb_calculator.estimate_from_landmarks(spine_curve_points)
        image_angle = self._estimate_backphoto_angle(preprocessed.image, spine_curve_points)
        if self._client is None:
            cobb_angle_degrees = round(max(0.0, min(65.0, (shared_angle * 0.4) + (image_angle * 0.6))), 1)
            return self._demo_backphoto_analysis(preprocessed.image, spine_curve_points=spine_curve_points, cobb_angle_degrees=cobb_angle_degrees)

        processed_path = image_path.with_suffix(".processed.jpg")
        import cv2

        cv2.imwrite(str(processed_path), preprocessed.image)

        try:
            object_task = self._infer(processed_path, self.settings.roboflow_object_model)
            class_task = self._infer(processed_path, self.settings.roboflow_classification_model)
            keypoint_task = self._infer(processed_path, self.settings.roboflow_keypoint_model)
            object_raw, class_raw, keypoint_raw = await asyncio.gather(object_task, class_task, keypoint_task)
        finally:
            processed_path.unlink(missing_ok=True)

        object_label, object_conf = self._detection_label(object_raw)
        class_label, class_conf = self._classification_label(class_raw)
        keypoint_label, keypoint_conf, asymmetry_score = self._keypoint_label(keypoint_raw)

        ensemble_score = round(
            (class_conf * 45.0) + (object_conf * 35.0) + (keypoint_conf * 20.0),
            2,
        )
        normalized_asymmetry = round(max(asymmetry_score, (object_conf * 100.0) * 0.25), 2)

        detected_label = "scoliosis" if ensemble_score >= 50.0 or class_label.lower() != "normal" else "normal"
        confidence_score = round(min(100.0, max(ensemble_score, normalized_asymmetry * 0.8)), 2)
        low_symmetry_capture = detected_label == "normal" or normalized_asymmetry < 15.0 or (confidence_score < 40.0 and asymmetry_score < 18.0)
        if low_symmetry_capture:
            cobb_angle_degrees = round(max(0.5, min(8.0, (asymmetry_score * 0.28) + (confidence_score * 0.02))), 1)
            detected_label = "normal"
            confidence_score = round(min(confidence_score, 40.0), 2)
        else:
            cobb_angle_degrees = round(max(0.5, min(55.0, (shared_angle * 0.35) + (image_angle * 0.65))), 1)

        return {
            "model_results": {
                "object_detection": {"model_id": self.settings.roboflow_object_model, "label": object_label, "confidence": object_conf, "raw": object_raw},
                "classification": {"model_id": self.settings.roboflow_classification_model, "label": class_label, "confidence": class_conf, "raw": class_raw},
                "keypoint_detection": {"model_id": self.settings.roboflow_keypoint_model, "label": keypoint_label, "confidence": keypoint_conf, "raw": keypoint_raw},
            },
            "detected_label": detected_label,
            "ensemble_score": ensemble_score,
            "asymmetry_score": normalized_asymmetry,
            "quantum_confidence_score": confidence_score,
            "risk_level": "high" if detected_label == "scoliosis" and confidence_score >= 70 else "moderate" if detected_label == "scoliosis" else "low",
            "cobb_angle_degrees": cobb_angle_degrees,
            "cobb_angle": {
                "value": cobb_angle_degrees,
                "confidence": confidence_score,
                "curve_location": "thoracolumbar",
                "measurement_notes": f"Back-photo curvature estimate derived from the traced spine path for {image_path.name}.",
            },
            "recommendations": self._backphoto_recommendations(detected_label, normalized_asymmetry, confidence_score),
            "exercise_tips": self._backphoto_exercise_tips(detected_label, normalized_asymmetry),
            "spine_curve_points": spine_curve_points,
        }

    def _demo_backphoto_analysis(self, image: Any, spine_curve_points: list[dict[str, float]], cobb_angle_degrees: float, object_label: str | None = None) -> dict[str, Any]:
        metrics = self.image_processor.extract_metrics(image)
        asymmetry_score = round(
            min(100.0, (metrics.left_right_asymmetry * 0.8) + (metrics.top_bottom_asymmetry * 0.4) + (metrics.vertical_tilt * 0.6)),
            2,
        )
        ensemble_score = round(
            min(100.0, (asymmetry_score * 0.5) + (metrics.edge_density * 0.25) + (metrics.contrast * 0.15) + (metrics.foreground_ratio * 0.1)),
            2,
        )
        quantum_confidence_score = round(
            min(100.0, max(35.0, (ensemble_score * 0.65) + (metrics.mean_brightness * 0.12) + (metrics.edge_density * 0.23))),
            2,
        )
        detected_label = "scoliosis" if asymmetry_score >= 18.0 or ensemble_score >= 40.0 else "normal"
        if detected_label == "normal":
            cobb_angle_degrees = round(max(0.5, min(8.0, (asymmetry_score * 0.28) + (quantum_confidence_score * 0.02))), 1)
        if object_label is None:
            object_label = "back_photo_detected" if detected_label == "scoliosis" else "symmetry_detected"
        return {
            "model_results": {
                "object_detection": {
                    "model_id": self.settings.roboflow_object_model,
                    "label": object_label,
                    "confidence": round(min(1.0, max(0.35, metrics.edge_density / 100.0)), 2),
                    "raw": {"demo_mode": True, "image_metrics": metrics.__dict__},
                },
                "classification": {
                    "model_id": self.settings.roboflow_classification_model,
                    "label": "scoliosis" if detected_label == "scoliosis" else "normal",
                    "confidence": round(min(1.0, max(0.3, quantum_confidence_score / 100.0)), 2),
                    "raw": {"demo_mode": True, "image_metrics": metrics.__dict__},
                },
                "keypoint_detection": {
                    "model_id": self.settings.roboflow_keypoint_model,
                    "label": "midline_shift" if metrics.left_right_asymmetry >= metrics.top_bottom_asymmetry else "balanced",
                    "confidence": round(min(1.0, max(0.25, metrics.vertical_tilt / 100.0)), 2),
                    "raw": {"demo_mode": True, "image_metrics": metrics.__dict__},
                },
            },
            "detected_label": detected_label,
            "ensemble_score": ensemble_score,
            "asymmetry_score": asymmetry_score,
            "quantum_confidence_score": quantum_confidence_score,
            "risk_level": "high" if detected_label == "scoliosis" and quantum_confidence_score >= 70 else "moderate" if detected_label == "scoliosis" else "low",
            "cobb_angle_degrees": cobb_angle_degrees,
            "cobb_angle": {
                "value": cobb_angle_degrees,
                "confidence": quantum_confidence_score,
                "curve_location": "thoracolumbar",
                "measurement_notes": "Demo back-photo curvature estimate derived from the traced spine path.",
            },
            "recommendations": self._backphoto_recommendations(detected_label, asymmetry_score, quantum_confidence_score),
            "exercise_tips": self._backphoto_exercise_tips(detected_label, asymmetry_score),
            "spine_curve_points": spine_curve_points,
        }

    def _estimate_backphoto_angle(self, image: Any, spine_curve_points: list[dict[str, float]]) -> float:
        if len(spine_curve_points) < 4:
            return 0.0

        metrics = self.image_processor.extract_metrics(image)
        x_values = [float(point["x"]) for point in spine_curve_points]
        y_values = [float(point["y"]) for point in spine_curve_points]
        center_x = sum(x_values) / len(x_values)
        vertical_span = max(y_values) - min(y_values) or 1.0
        apex_shift = max(abs(x_value - center_x) for x_value in x_values)
        lateral_span = max(x_values) - min(x_values)
        curve_energy = sum(abs(x_values[index] - x_values[index - 1]) for index in range(1, len(x_values)))
        direction_changes = sum(
            1
            for index in range(2, len(x_values))
            if (x_values[index] - x_values[index - 1]) * (x_values[index - 1] - x_values[index - 2]) < 0
        )
        curve_component = (apex_shift / vertical_span) * 45.0
        spread_component = (lateral_span / vertical_span) * 24.0
        energy_component = (curve_energy / vertical_span) * 12.0
        direction_component = direction_changes * 4.0
        metric_component = (metrics.left_right_asymmetry * 0.10) + (metrics.top_bottom_asymmetry * 0.06) + (metrics.vertical_tilt * 0.08)
        return round(max(0.0, min(55.0, curve_component + spread_component + energy_component + direction_component + metric_component)), 2)

    def _backphoto_recommendations(self, detected_label: str, asymmetry_score: float, confidence_score: float) -> list[str]:
        if detected_label == "normal" and confidence_score < 40:
            return [
                f"Low-confidence capture ({confidence_score:.1f}%). Retake the photo with the full back visible and shoulders relaxed.",
                f"Current asymmetry estimate is {asymmetry_score:.1f}%; keep the camera level and center the torso before re-scanning.",
            ]

        if asymmetry_score < 20.0:
            return [
                f"Subtle imbalance detected ({asymmetry_score:.1f}%). Repeat the photo with both shoulders and hips fully visible.",
                "Use a neutral stance and stand a half-step farther from the camera for cleaner alignment checks.",
            ]

        if asymmetry_score < 40.0:
            return [
                f"Moderate asymmetry pattern ({asymmetry_score:.1f}%) suggests a posture review and follow-up screening.",
                "Compare this photo with a repeat image taken after relaxing the shoulders and aligning the pelvis.",
            ]

        recommendations = [
            f"Back photo suggests spinal asymmetry with an ensemble score of {asymmetry_score:.1f}%.",
            f"Refer for clinical assessment and X-ray confirmation if symptoms persist or the image shows visible imbalance.",
        ]
        if asymmetry_score >= 50:
            recommendations.append(f"High asymmetry detected across key landmarks ({asymmetry_score:.1f}%); prioritize clinical review.")
        if confidence_score >= 70:
            recommendations.append(f"Quantum confidence is high at {confidence_score:.1f}%, but clinical validation is still required.")
        return recommendations

    def _backphoto_exercise_tips(self, detected_label: str, asymmetry_score: float) -> list[str]:
        if detected_label == "normal" and asymmetry_score < 20.0:
            return [
                "Gentle posture reset drills",
                "Wall-supported shoulder alignment holds",
                "Daily standing symmetry checks",
            ]

        if asymmetry_score < 40.0:
            return [
                "Scapular control exercises",
                "Thoracic opening stretches",
                "Core bracing with neutral pelvis",
            ]

        if asymmetry_score < 60.0:
            return [
                "Physiotherapist-guided trunk elongation",
                "Side-shift correction under supervision",
                "Breathing drills to expand rib mobility",
            ]

        return [
            "Specialist-supervised postural correction",
            "Controlled side-plank or stabilization work",
            "Clinical reassessment before intensive exercise",
        ]
