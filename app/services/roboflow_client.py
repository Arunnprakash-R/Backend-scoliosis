from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from inference_sdk import InferenceHTTPClient
except ImportError:  # pragma: no cover - optional in local dev environments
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
            "recommendations": self._backphoto_recommendations(detected_label, normalized_asymmetry, confidence_score),
        }

    def _backphoto_recommendations(self, detected_label: str, asymmetry_score: float, confidence_score: float) -> list[str]:
        if detected_label == "normal" and confidence_score < 40:
            return [
                "Repeat the photo in a neutral standing posture with shoulders fully visible.",
                "Ensure the camera is level and the subject is centered.",
            ]
        recommendations = [
            "Back photo powered by Roboflow ensemble indicates possible spinal asymmetry.",
            "Refer for clinical assessment and X-ray confirmation if symptoms persist.",
        ]
        if asymmetry_score >= 50:
            recommendations.append("High asymmetry detected across key landmarks; prioritize clinical review.")
        if confidence_score >= 70:
            recommendations.append("Quantum confidence is high, but clinical validation is still required.")
        return recommendations
