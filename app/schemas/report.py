from __future__ import annotations

from pydantic import BaseModel, Field


class ReportGenerateRequest(BaseModel):
    session_id: str
    include_tamil: bool = True
    title: str = Field(default="Scoliosis Quantum-Hybrid Scoliosis Report")


class ReportGenerateResponse(BaseModel):
    session_id: str
    filename: str
    download_url: str
    pages: int = 0
