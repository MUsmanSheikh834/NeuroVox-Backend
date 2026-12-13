"""FastAPI application entrypoint for NeuroVox Backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import settings
from app.ml.phantom_seed import ensure_seeded_cases


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    ensure_seeded_cases()
    yield


app = FastAPI(
    title="NeuroVox Research Workstation API",
    description="Federated 3D Brain Tumor Segmentation, Task-Aware Volumetric MRI Compression & Molecular Identification",
    version=settings.version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["x-request-id"],
)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    req_id = request.headers.get("x-request-id", "")
    headers = {"x-request-id": req_id} if req_id else {}
    return JSONResponse(
        status_code=exc.status_code,
        content={"message": str(exc.detail), "error": str(exc.detail)},
        headers=headers,
    )


app.include_router(router)
