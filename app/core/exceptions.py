from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class SicilosisError(Exception):
    def __init__(self, message: str, status_code: int = 400, code: str = "sicilosis_error") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class ModelUnavailableError(SicilosisError):
    def __init__(self, message: str = "Required model pipeline is unavailable") -> None:
        super().__init__(message, status_code=503, code="model_unavailable")


class FileValidationError(SicilosisError):
    def __init__(self, message: str = "Invalid upload") -> None:
        super().__init__(message, status_code=422, code="file_validation_error")


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(SicilosisError)
    async def _handle_sicilosis_error(_: Request, exc: SicilosisError):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message, "code": exc.code})
