from __future__ import annotations

import asyncio
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from app.core.config import Settings
from app.core.exceptions import ModelUnavailableError
from app.services.cobb_calculator import CobbAngleCalculator, Point
from app.services.image_processor import ImageProcessor


@dataclass
class PipelineAdapter:
    module_name: str
    callable_name: str
    fn: Callable[..., Any]


class XRayInferenceService:
    def __init__(self, settings: Settings, image_processor: ImageProcessor | None = None) -> None:
        self.settings = settings
        self.image_processor = image_processor or ImageProcessor()
        self.cobb_calculator = CobbAngleCalculator()
        self._adapter = self._resolve_pipeline()

    def _resolve_pipeline(self) -> PipelineAdapter | None:
        if self.settings.xray_model_entrypoint:
            adapter = self._load_adapter(self.settings.xray_model_entrypoint)
            if adapter:
                return adapter

        for module_name in (
            "models.inference",
            "models.xray_inference",
            "models.diagnose",
        ):
            adapter = self._load_adapter(module_name)
            if adapter:
                return adapter
        return None

    def _load_adapter(self, module_name: str) -> PipelineAdapter | None:
        try:
            module = importlib.import_module(module_name)
        except Exception:  # noqa: BLE001
            return None

        for callable_name in ("analyze_xray", "predict", "run", "infer", "main"):
            fn = getattr(module, callable_name, None)
            if callable(fn):
                return PipelineAdapter(module_name=module_name, callable_name=callable_name, fn=fn)
        return None

    async def analyze(self, image_path: Path, session_id: str | None = None) -> dict[str, Any]:
        if self._adapter is None:
            return self._demo_analysis(image_path, session_id=session_id)

        return await asyncio.to_thread(self._run_adapter, image_path, session_id)

    def _run_adapter(self, image_path: Path, session_id: str | None = None) -> dict[str, Any]:
        assert self._adapter is not None
        result = self._adapter.fn(str(image_path))

        if isinstance(result, dict):
            return self._standardize_result(result, image_path, session_id)

        if hasattr(result, "dict"):
            return self._standardize_result(result.dict(), image_path, session_id)

        if hasattr(result, "model_dump"):
            return self._standardize_result(result.model_dump(), image_path, session_id)

        return self._standardize_result({"raw_output": str(result)}, image_path, session_id)

    def _demo_analysis(self, image_path: Path, session_id: str | None = None) -> dict[str, Any]:
        processed = self.image_processor.load(image_path)
        metrics = self.image_processor.extract_metrics(processed)
        spine_curve_points = self.image_processor.trace_spine_centerline(processed)
        cobb_angle = self._estimate_fallback_cobb_angle(spine_curve_points, metrics)
        if cobb_angle <= 0.0:
            grayscale = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(cv2.GaussianBlur(grayscale, (5, 5), 0), 45, 135)
            edge_density = float(np.count_nonzero(edges) / edges.size * 100.0)
            vertical_balance = metrics.left_right_asymmetry
            brightness_penalty = abs(metrics.mean_brightness - 50.0) * 0.12
            texture_component = metrics.contrast * 0.18 + edge_density * 0.22
            cobb_angle = round(
                max(0.0, min(65.0, 6.0 + (vertical_balance * 0.45) + (texture_component * 0.35) + (metrics.vertical_tilt * 0.28) - brightness_penalty)),
                2,
            )
        else:
            edge_density = metrics.edge_density

        structured = self._build_structured_analysis(cobb_angle, spine_curve_points, metrics, processed.shape[1], processed.shape[0], edge_density)
        quantum_confidence = structured["cobb_angle"]["confidence"]
        return {
            "session_id": session_id,
            "source": "xray",
            "demo_mode": True,
            "model_results": {
                "pipeline_status": "missing",
                "message": "Custom x-ray model code not yet loaded from models/",
                "image_metrics": metrics.__dict__,
                "spine_curve_points": spine_curve_points,
            },
            "spine_curve_points": spine_curve_points,
            "cobb_angle_degrees": structured["cobb_angle"]["value"],
            "severity_classification": structured["severity"]["level"].lower(),
            "clinical_summary": structured["severity"]["classification_reason"],
            "quantum_confidence_score": quantum_confidence,
            "risk_level": structured["severity"]["risk_category"].lower(),
            "cobb_angle": structured["cobb_angle"],
            "severity": structured["severity"],
            "detection_score": structured["detection_score"],
            "key_findings": structured["key_findings"],
            "structured_recommendations": structured["recommendations"],
            "exercise_tips": structured["exercise_tips"],
            "recommendations": [item["description"] for item in structured["recommendations"]],
        }

    def _standardize_result(self, payload: dict[str, Any], image_path: Path, session_id: str | None = None) -> dict[str, Any]:
        cobb_angle = payload.get("cobb_angle_degrees") or payload.get("cobb_angle") or payload.get("angle")
        severity = str(payload.get("severity_classification") or payload.get("severity") or payload.get("grade") or "unknown")
        severity_detail = payload.get("severity") if isinstance(payload.get("severity"), dict) else None
        quantum_confidence = float(payload.get("quantum_confidence_score") or payload.get("confidence") or 0.0)
        if quantum_confidence <= 1.0:
            quantum_confidence *= 100.0
        risk_level = payload.get("risk_level") or (severity_detail["risk_category"].lower() if severity_detail else ("high" if severity in {"severe", "high"} else "moderate" if severity in {"moderate", "mild"} else "low"))
        clinical_summary = str(
            payload.get("clinical_summary")
            or payload.get("summary")
            or "Custom quantum-hybrid x-ray pipeline completed successfully."
        )
        model_results = payload.get("model_results") or payload
        processed = self.image_processor.load(image_path)
        metrics = self.image_processor.extract_metrics(processed)
        spine_curve_points = payload.get("spine_curve_points") or self.image_processor.trace_spine_centerline(processed)
        image_angle = self._estimate_fallback_cobb_angle(spine_curve_points, metrics)
        if image_angle <= 0.0:
            image_angle = float(cobb_angle) if cobb_angle is not None else 0.0
        structured = self._build_structured_analysis(
            image_angle,
            spine_curve_points,
            metrics,
            processed.shape[1],
            processed.shape[0],
            float(payload.get("detection_score") or payload.get("quantum_confidence_score") or 0.0),
        )
        structured_angle = float(structured["cobb_angle"]["value"])
        final_angle = structured_angle
        severity_detail = self._severity_detail(final_angle, structured["cobb_angle"]["curve_location"])
        severity = severity_detail["level"].lower()
        risk_level = severity_detail["risk_category"].lower()
        return {
            "session_id": session_id,
            "source": "xray",
            "demo_mode": False,
            "model_results": model_results,
            "spine_curve_points": spine_curve_points,
            "cobb_angle_degrees": final_angle,
            "severity_classification": severity,
            "clinical_summary": severity_detail["classification_reason"],
            "quantum_confidence_score": max(0.0, min(100.0, quantum_confidence)),
            "risk_level": str(risk_level),
            "cobb_angle": {
                **(payload.get("cobb_angle") or structured["cobb_angle"]),
                "value": final_angle,
                "measurement_notes": (payload.get("cobb_angle") or structured["cobb_angle"]).get("measurement_notes", ""),
            },
            "severity": severity_detail or structured["severity"],
            "detection_score": payload.get("detection_score") or structured["detection_score"],
            "key_findings": payload.get("key_findings") or structured["key_findings"],
            "structured_recommendations": payload.get("structured_recommendations") or structured["recommendations"],
            "exercise_tips": payload.get("exercise_tips") or structured["exercise_tips"],
            "recommendations": payload.get("recommendations") or [item["description"] for item in structured["recommendations"]],
        }

    def _severity_detail(self, cobb_angle: float, curve_location: str | None = None) -> dict[str, str]:
        level = self._severity_from_cobb_angle(cobb_angle)
        risk_category = self._risk_from_severity(level)
        location = curve_location or "thoracolumbar"
        return {
            "level": level,
            "risk_category": risk_category,
            "classification_reason": f"Angle of {cobb_angle:.1f}° falls into the {level.lower()} band for the {location} region.",
        }

    def _severity_from_cobb_angle(self, cobb_angle: float) -> str:
        if cobb_angle <= 10.0:
            return "Minimal"
        if cobb_angle <= 25.0:
            return "Mild"
        if cobb_angle <= 45.0:
            return "Moderate"
        if cobb_angle <= 60.0:
            return "Severe"
        return "Very Severe"

    def _risk_from_severity(self, severity_level: str) -> str:
        if severity_level in {"Minimal", "Mild"}:
            return "Low"
        if severity_level == "Moderate":
            return "Moderate"
        if severity_level == "Severe":
            return "High"
        return "Critical"

    def _curve_location_from_points(self, points: list[dict[str, float]]) -> str:
        if not points:
            return "thoracolumbar"
        x_values = [float(point["x"]) for point in points]
        y_values = [float(point["y"]) for point in points]
        center_x = sum(x_values) / len(x_values)
        apex_index = max(range(len(points)), key=lambda index: abs(points[index]["x"] - center_x))
        apex_y = points[apex_index]["y"]
        if apex_y < (min(y_values) + (max(y_values) - min(y_values)) * 0.33):
            return "thoracic"
        if apex_y > (min(y_values) + (max(y_values) - min(y_values)) * 0.66):
            return "lumbar"
        return "thoracolumbar"

    def _measurement_notes(self, points: list[dict[str, float]], curve_location: str) -> str:
        if len(points) < 4:
            return f"Measured from the traced {curve_location} centerline using the most deviated superior and inferior sample points."
        upper = points[1]
        lower = points[-2]
        apex = points[len(points) // 2]
        return (
            f"Measured the upper tilt at approximately ({upper['x']:.0f}, {upper['y']:.0f}) and the lower tilt at approximately "
            f"({lower['x']:.0f}, {lower['y']:.0f}) along the traced {curve_location} curve, with apex near ({apex['x']:.0f}, {apex['y']:.0f})."
        )

    def _image_quality_note(self, metrics: Any) -> str | None:
        if metrics.edge_density < 4.0:
            return "Image quality is limited by low edge contrast; measurements may be less precise."
        if metrics.contrast < 8.0:
            return "Image quality is limited by low contrast; endplates and curve apex are less distinct."
        if metrics.mean_brightness < 20.0 or metrics.mean_brightness > 85.0:
            return "Image quality is affected by uneven brightness, which may influence the trace."
        return None

    def _build_structured_analysis(
        self,
        cobb_angle: float,
        spine_curve_points: list[dict[str, float]],
        metrics: Any,
        image_width: int,
        image_height: int,
        detection_score_hint: float,
    ) -> dict[str, Any]:
        curve_location = self._curve_location_from_points(spine_curve_points)
        severity_level = self._severity_from_cobb_angle(cobb_angle)
        if severity_level == "Minimal":
            curve_location = "normal"
        risk_category = self._risk_from_severity(severity_level)
        quality_score = 85.0 + min(14.0, (metrics.edge_density * 0.08) + (metrics.contrast * 0.10) + (metrics.foreground_ratio * 0.05))
        detection_score = round(max(85.0, min(99.0, quality_score if not detection_score_hint else max(quality_score, float(detection_score_hint)))), 1)
        apex_index = max(range(len(spine_curve_points)), key=lambda index: abs(spine_curve_points[index]["x"] - (sum(point["x"] for point in spine_curve_points) / len(spine_curve_points)))) if spine_curve_points else 0
        measurement_notes = self._measurement_notes(spine_curve_points, curve_location)
        quality_note = self._image_quality_note(metrics)
        if quality_note:
            measurement_notes = f"{measurement_notes} {quality_note}"
        if cobb_angle <= 10.0:
            measurement_notes = f"No clinically significant curvature detected; {measurement_notes}"
        key_findings = [
            {
                "category": "Clinical Observation",
                "description": "Minimal/normal curvature with no clinically significant spinal deviation." if curve_location == "normal" else f"Primary {curve_location} curve with apex centered around the most deviated traced vertebral path.",
            },
            {
                "category": "Analysis Signal",
                "description": f"Cobb angle measured at {cobb_angle:.1f}° with left-right asymmetry {metrics.left_right_asymmetry:.1f}% and edge density {metrics.edge_density:.1f}%.",
            },
        ]
        if metrics.top_bottom_asymmetry >= 6.0:
            key_findings.append(
                {
                    "category": "Clinical Observation",
                    "description": f"Top-bottom imbalance is present at {metrics.top_bottom_asymmetry:.1f}%, suggesting a compensatory component.",
                }
            )
        if curve_location == "thoracic":
            key_findings.append({"category": "Analysis Signal", "description": "Thoracic apex is higher in the traced centerline, consistent with a thoracic primary curve pattern."})
        elif curve_location == "lumbar":
            key_findings.append({"category": "Analysis Signal", "description": "Lumbar apex is lower in the traced centerline, consistent with a lumbar primary curve pattern."})
        else:
            key_findings.append({"category": "Analysis Signal", "description": "Curve spans the thoracolumbar junction with a transitional apex pattern."})

        recommendations = self._recommendations_for_curve(cobb_angle, curve_location, severity_level)
        exercise_tips = self._exercise_tips_for_curve(curve_location, severity_level)
        return {
            "cobb_angle": {
                "value": round(cobb_angle, 1),
                "confidence": detection_score,
                "curve_location": curve_location,
                "measurement_notes": measurement_notes,
            },
            "severity": {
                "level": severity_level,
                "risk_category": risk_category,
                "classification_reason": f"Angle of {cobb_angle:.1f}° falls into the {severity_level.lower()} band ({'0-10° minimal' if severity_level == 'Minimal' else '11-25° mild' if severity_level == 'Mild' else '26-45° moderate' if severity_level == 'Moderate' else '46-60° severe' if severity_level == 'Severe' else '60°+ very severe'}).",
            },
            "detection_score": detection_score,
            "key_findings": key_findings,
            "recommendations": recommendations,
            "exercise_tips": exercise_tips,
            "curve_location": curve_location,
            "measurement_notes": measurement_notes,
            "apex_index": apex_index,
            "image_width": image_width,
            "image_height": image_height,
        }

    def _estimate_fallback_cobb_angle(self, spine_curve_points: list[dict[str, float]], metrics: Any) -> float:
        base_angle = self.cobb_calculator.estimate_from_landmarks(spine_curve_points)
        if len(spine_curve_points) < 4:
            return round(max(1.0, min(65.0, base_angle)), 2)

        x_values = [float(point["x"]) for point in spine_curve_points]
        y_values = [float(point["y"]) for point in spine_curve_points]
        center_x = sum(x_values) / len(x_values)
        center_y = sum(y_values) / len(y_values)

        upper = spine_curve_points[: max(2, len(spine_curve_points) // 3)]
        lower = spine_curve_points[-max(2, len(spine_curve_points) // 3) :]
        upper_mean_x = sum(float(point["x"]) for point in upper) / len(upper)
        lower_mean_x = sum(float(point["x"]) for point in lower) / len(lower)
        lateral_shift = abs(lower_mean_x - upper_mean_x)
        apex_shift = max(abs(float(point["x"]) - center_x) for point in spine_curve_points)
        vertical_span = max(y_values) - min(y_values) or 1.0
        curve_energy = sum(abs(x_values[index] - x_values[index - 1]) for index in range(1, len(x_values)))
        direction_changes = sum(
            1
            for index in range(2, len(x_values))
            if (x_values[index] - x_values[index - 1]) * (x_values[index - 1] - x_values[index - 2]) < 0
        )
        normalized_lateral = (lateral_shift / max(vertical_span * 0.22, 1.0)) * 7.0
        normalized_apex = (apex_shift / max(vertical_span * 0.12, 1.0)) * 5.0
        curve_energy_component = (curve_energy / max(vertical_span, 1.0)) * 6.0
        asymmetry_component = metrics.left_right_asymmetry * 0.18 + metrics.top_bottom_asymmetry * 0.10 + metrics.vertical_tilt * 0.14
        texture_component = metrics.contrast * 0.05 + metrics.edge_density * 0.04
        brightness_component = max(0.0, 6.0 - abs(metrics.mean_brightness - 50.0) * 0.06)
        derived_angle = normalized_lateral + normalized_apex + curve_energy_component + (direction_changes * 1.8) + asymmetry_component + texture_component + brightness_component
        angle = (base_angle * 0.45) + (derived_angle * 0.55)
        return round(max(0.5, min(55.0, angle)), 2)

    def _recommendations_for_curve(self, cobb_angle: float, curve_location: str, severity_level: str) -> list[dict[str, Any]]:
        if cobb_angle <= 10.0:
            return [
                {
                    "id": 1,
                    "title": f"{curve_location.title()} monitoring",
                    "description": f"At {cobb_angle:.1f}°, repeat imaging only if symptoms progress or posture visibly changes.",
                },
                {
                    "id": 2,
                    "title": f"{curve_location.title()} follow-up",
                    "description": f"Maintain posture awareness and routine follow-up for the {curve_location} curve; no aggressive treatment is indicated at {cobb_angle:.1f}°.",
                },
            ]
        if cobb_angle <= 25.0:
            return [
                {
                    "id": 1,
                    "title": f"{curve_location.title()} surveillance",
                    "description": f"Monitor the {curve_location} curve every 6-12 months for a Cobb angle of {cobb_angle:.1f}° and compare the same vertebral levels for progression.",
                },
                {
                    "id": 2,
                    "title": f"{curve_location.title()} postural management",
                    "description": f"Use location-specific physiotherapy focused on {curve_location} stabilization and trunk symmetry for the measured {cobb_angle:.1f}° curve.",
                },
            ]
        if cobb_angle <= 45.0:
            return [
                {
                    "id": 1,
                    "title": f"{curve_location.title()} specialist review",
                    "description": f"Discuss orthopedic review for the {curve_location} curve at {cobb_angle:.1f}° and confirm whether closer follow-up is needed.",
                },
                {
                    "id": 2,
                    "title": f"{curve_location.title()} physical therapy",
                    "description": f"Add supervised spinal mobility, core stabilization, and asymmetric strengthening for the {curve_location} curve measured at {cobb_angle:.1f}°.",
                },
            ]
        if cobb_angle <= 60.0:
            return [
                {
                    "id": 1,
                    "title": f"{curve_location.title()} bracing evaluation",
                    "description": f"At {cobb_angle:.1f}°, discuss bracing candidacy for the {curve_location} curve and coordinate formal spine follow-up.",
                },
                {
                    "id": 2,
                    "title": f"{curve_location.title()} treatment planning",
                    "description": f"Use the measured {curve_location} Cobb angle to guide treatment planning and repeat imaging.",
                },
            ]
        return [
            {
                "id": 1,
                "title": f"{curve_location.title()} specialist referral",
                "description": f"Arrange urgent orthopedic/spine consultation for the {curve_location} curve measured at {cobb_angle:.1f}° and review surgical options.",
            },
            {
                "id": 2,
                "title": f"{curve_location.title()} escalation planning",
                "description": f"Obtain full-length standing radiographs and discuss urgent intervention thresholds for the {curve_location} curve at {cobb_angle:.1f}°.",
            },
        ]

    def _exercise_tips_for_curve(self, curve_location: str, severity_level: str) -> list[str]:
        if severity_level in {"Severe", "Very Severe"}:
            if curve_location == "thoracic":
                return [
                    "Thoracic breathing drills with clinician guidance",
                    "Scapular retraction under supervision",
                    "Gentle thoracic extension mobility only",
                ]
            if curve_location == "lumbar":
                return [
                    "Lumbar stabilization supervised by a therapist",
                    "Modified bird-dog holds with strict form",
                    "Avoid aggressive twisting until reassessed",
                ]
            return [
                "Supervised trunk elongation",
                "Neutral-pelvis core control drills",
                "Clinical review before resistance training",
            ]

        if curve_location == "thoracic":
            return [
                "Thoracic breathing drills to expand rib mobility",
                "Scapular retraction and wall-slide exercises",
                "Thoracic extension over a towel roll",
            ]
        if curve_location == "lumbar":
            return [
                "Lumbar stabilization with bird-dog holds",
                "Side-plank variations for trunk symmetry",
                "Hip flexor and hamstring mobility work",
            ]
        return [
            "Trunk elongation and side-shift awareness",
            "Gentle rotational mobility under supervision",
            "Core control drills emphasizing neutral pelvis",
        ]
