from __future__ import annotations

import asyncio
import time
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4


@dataclass
class SessionRecord:
    session_id: str
    created_at: float
    expires_at: float
    payload: dict[str, Any] = field(default_factory=dict)


class SessionStore:
    def __init__(self, ttl_minutes: int = 180) -> None:
        self.ttl_seconds = ttl_minutes * 60
        self._sessions: MutableMapping[str, SessionRecord] = {}
        self._lock = asyncio.Lock()

    def new_session_id(self) -> str:
        return uuid4().hex

    async def create(self, payload: dict[str, Any] | None = None) -> SessionRecord:
        session_id = self.new_session_id()
        now = time.time()
        record = SessionRecord(
            session_id=session_id,
            created_at=now,
            expires_at=now + self.ttl_seconds,
            payload=payload or {},
        )
        async with self._lock:
            self._sessions[session_id] = record
        return record

    async def get(self, session_id: str) -> SessionRecord | None:
        async with self._lock:
            record = self._sessions.get(session_id)
            if record is None:
                return None
            if record.expires_at < time.time():
                self._sessions.pop(session_id, None)
                return None
            return record

    async def upsert_payload(self, session_id: str, key: str, value: Any) -> SessionRecord:
        async with self._lock:
            record = self._sessions.get(session_id)
            if record is None:
                now = time.time()
                record = SessionRecord(
                    session_id=session_id,
                    created_at=now,
                    expires_at=now + self.ttl_seconds,
                    payload={},
                )
                self._sessions[session_id] = record
            record.payload[key] = value
            return record

    async def cleanup(self) -> int:
        now = time.time()
        async with self._lock:
            expired = [key for key, record in self._sessions.items() if record.expires_at < now]
            for key in expired:
                self._sessions.pop(key, None)
        return len(expired)
