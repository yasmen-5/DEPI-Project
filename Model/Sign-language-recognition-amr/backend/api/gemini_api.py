"""
Gemini API Router.

Endpoints for configuring, testing, and evaluating sign language candidates
using the Gemini-assisted recognition service.
"""
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend.services.gemini_service import GeminiEvaluator

router = APIRouter(prefix="/api/gemini", tags=["Gemini"])


class GeminiConfigUpdate(BaseModel):
    model_config = {"protected_namespaces": (), "extra": "forbid"}
    enabled: Optional[bool] = None
    model_name: Optional[str] = None


class CandidateItem(BaseModel):
    label: str
    confidence: float = 0.0
    rank: Optional[int] = None
    arabic_label: Optional[str] = None


class GeminiEvaluateRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    candidates: List[CandidateItem] = Field(..., min_items=1)
    sentence_context: Optional[str] = ""
    recent_predictions: Optional[List[str]] = Field(default_factory=list)
    model_id: Optional[str] = "recognition_model"


def get_gemini_service(request: Request) -> GeminiEvaluator:
    """Retrieve or initialize GeminiEvaluator from app.state."""
    evaluator = getattr(request.app.state, "gemini_evaluator", None)
    if evaluator is None:
        evaluator = GeminiEvaluator()
        request.app.state.gemini_evaluator = evaluator
    return evaluator


@router.get("/config")
def get_config(request: Request) -> Dict[str, Any]:
    """Return public Gemini status and operational metrics."""
    evaluator = get_gemini_service(request)
    return evaluator.get_config()


@router.post("/config")
def update_config(payload: GeminiConfigUpdate, request: Request) -> Dict[str, Any]:
    """Update public Gemini configuration; credentials remain server-side."""
    evaluator = get_gemini_service(request)
    updated = evaluator.update_config(
        enabled=payload.enabled,
        model_name=payload.model_name,
    )
    return {"message": "Gemini configuration updated successfully.", "config": updated}


@router.post("/test-connection")
def test_connection(request: Request) -> Dict[str, Any]:
    """Test live connectivity to the Gemini API."""
    evaluator = get_gemini_service(request)
    res = evaluator.test_connection()
    return res


@router.post("/evaluate")
def evaluate_candidates(payload: GeminiEvaluateRequest, request: Request) -> Dict[str, Any]:
    """
    Evaluate top-5 candidate predictions and select the most plausible candidate or abstain.
    """
    evaluator = get_gemini_service(request)
    candidates_dict = [c.dict() for c in payload.candidates]
    result = evaluator.evaluate_candidates(
        candidates=candidates_dict,
        sentence_context=payload.sentence_context or "",
        recent_predictions=payload.recent_predictions or [],
        model_id=payload.model_id or "recognition_model",
    )
    return result
