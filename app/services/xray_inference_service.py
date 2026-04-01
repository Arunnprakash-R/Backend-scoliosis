from __future__ import annotations

import asyncio
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from app.core.config import Settings
from app.core.exceptions import ModelUnavailableError
from app.services.cobb_calculator import CobbAngleCalculator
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
        height, width = processed.shape[:2]
        diagonal = (width**2 + height**2) ** 0.5
        cobb_angle = round(min(65.0, max(0.0, diagonal % 42.0 + 8.0)), 2)
        severity = "mild" if cobb_angle < 15 else "moderate" if cobb_angle < 25 else "severe"
        quantum_confidence = round(52.0 + (cobb_angle / 2.0), 2)
        return {
            "session_id": session_id,
            "source": "xray",
            "demo_mode": True,
            "model_results": {
                "pipeline_status": "missing",
                "message": "Custom x-ray model code not yet loaded from models/",
            },
            "cobb_angle_degrees": cobb_angle,
            "severity_classification": severity,
            "clinical_summary": "Demo mode is active. Paste your existing quantum-hybrid x-ray code into models/ to enable live inference.",
            "quantum_confidence_score": quantum_confidence,
            "risk_level": "high" if severity == "severe" else "moderate" if severity == "moderate" else "low",
            "recommendations": [
                "Upload the existing quantum-hybrid model code into models/ for live inference.",
                "Correlate the x-ray result with physical examination and clinical history.",
            ],
        }

    def _standardize_result(self, payload: dict[str, Any], image_path: Path, session_id: str | None = None) -> dict[str, Any]:
        cobb_angle = payload.get("cobb_angle_degrees") or payload.get("cobb_angle") or payload.get("angle")
        severity = str(payload.get("severity_classification") or payload.get("severity") or payload.get("grade") or "unknown")
        quantum_confidence = float(payload.get("quantum_confidence_score") or payload.get("confidence") or 0.0)
        if quantum_confidence <= 1.0:
            quantum_confidence *= 100.0
        risk_level = payload.get("risk_level") or ("high" if severity in {"severe", "high"} else "moderate" if severity in {"moderate", "mild"} else "low")
        clinical_summary = str(
            payload.get("clinical_summary")
            or payload.get("summary")
            or "Custom quantum-hybrid x-ray pipeline completed successfully."
        )
        recommendations = payload.get("recommendations") or [
            "Review the x-ray with a qualified clinician.",
            "Track Cobb angle changes over time if follow-up imaging is available.",
        ]
        model_results = payload.get("model_results") or payload
        return {
            "session_id": session_id,
            "source": "xray",
            "demo_mode": False,
            "model_results": model_results,
            "cobb_angle_degrees": float(cobb_angle) if cobb_angle is not None else None,
            "severity_classification": severity,
            "clinical_summary": clinical_summary,
            "quantum_confidence_score": max(0.0, min(100.0, quantum_confidence)),
            "risk_level": str(risk_level),
            "recommendations": list(recommendations),
        }
