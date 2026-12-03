"""Compatibility entry point for the Task 116 inference service."""

from src.inference.service import (
    InferenceService,
    InferenceServiceError,
    build_inference_service,
    create_app,
)

__all__ = [
    "InferenceService",
    "InferenceServiceError",
    "build_inference_service",
    "create_app",
]
