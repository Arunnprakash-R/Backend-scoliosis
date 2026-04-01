from __future__ import annotations

from dataclasses import dataclass, field

from app.services.session_store import SessionStore


@dataclass
class AppState:
    session_store: SessionStore = field(default_factory=SessionStore)
    roboflow_client: object | None = None
    xray_service: object | None = None
