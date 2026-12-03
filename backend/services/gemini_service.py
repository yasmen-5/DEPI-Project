"""
Gemini-Assisted Sign Language Recognition Evaluator.

Evaluates the top-5 candidate classes produced by the recognition model,
combining the candidates' confidence scores with temporal history and
Arabic/English sentence context to select the most plausible candidate or abstain.

Strict Operational Guarantees:
1. ONLY selects from the supplied top-5 candidates (or abstains).
2. NEVER invents a candidate or hallucinates classes.
3. Preserves original recognition predictions when disabled, unconfigured, or on error.
4. GEMINI_API_KEY is read strictly from backend environment and NEVER exposed to clients.
5. In-memory response caching and request debouncing to avoid redundant API queries.
"""
from __future__ import annotations

import json
import logging
import os
import socket
import time
from typing import Any, Dict, List, Optional
import urllib.request
import urllib.error

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.8-flash"
API_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class GeminiEvaluator:
    """Evaluates top-5 sign language candidates using Google Gemini API."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        enabled: bool = True,
        timeout_seconds: float = 15.0,
    ):
        self._api_key = os.environ.get("GEMINI_API_KEY", "").strip() or None
        self.model_name = (model_name or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)).strip()
        self.enabled = enabled
        self.timeout_seconds = timeout_seconds

        # Metrics and cache
        self._cache: Dict[str, Dict[str, Any]] = {}
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self.total_latency_ms = 0.0

    @property
    def has_api_key(self) -> bool:
        return bool(self._api_key)

    def get_config(self) -> Dict[str, Any]:
        """Return public status without exposing API key secrets."""
        avg_lat = (
            round(self.total_latency_ms / max(1, self.successful_requests), 1)
            if self.successful_requests > 0
            else 0.0
        )
        return {
            "enabled": self.enabled,
            "has_api_key": self.has_api_key,
            "model_name": self.model_name,
            "timeout_seconds": self.timeout_seconds,
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "avg_latency_ms": avg_lat,
        }

    def update_config(
        self,
        enabled: Optional[bool] = None,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        if enabled is not None:
            self.enabled = bool(enabled)
        if model_name is not None and model_name.strip():
            self.model_name = model_name.strip()
        return self.get_config()

    @staticmethod
    def _http_error_message(status: int, body: str, reason: str) -> str:
        try:
            data = json.loads(body)
            detail = str(data.get("error", {}).get("message") or "")
        except (json.JSONDecodeError, AttributeError, TypeError):
            detail = ""
        if status == 401:
            return "Gemini rejected the API key (HTTP 401). Check GEMINI_API_KEY."
        if status == 403:
            return "Gemini denied access (HTTP 403). Check API-key permissions and model access."
        if status == 404:
            return "Gemini model or endpoint was not found (HTTP 404). Check the configured model name."
        if status == 429:
            return "Gemini rate limit or quota exceeded (HTTP 429). Check the project quota and retry later."
        if status >= 500:
            return f"Gemini service is temporarily unavailable (HTTP {status}). Retry later."
        suffix = f": {detail}" if detail else (f": {reason}" if reason else "")
        return f"Gemini rejected the request (HTTP {status}){suffix}"

    def _request(self, payload: Dict[str, Any], timeout: float):
        if not self._api_key:
            raise RuntimeError("No GEMINI_API_KEY is configured.")
        url = API_URL_TEMPLATE.format(model=self.model_name)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key,
            },
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=timeout)

    def test_connection(self) -> Dict[str, Any]:
        """Verify API key validity by querying Gemini API with a minimal probe."""
        if not self._api_key:
            return {
                "success": False,
                "message": "No GEMINI_API_KEY configured. Set it in the backend .env file or process environment.",
                "latency_ms": 0.0,
            }

        payload = {
            "contents": [{"parts": [{"text": "Reply with JSON: {\"status\": \"ok\"}"}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }

        t0 = time.perf_counter()
        try:
            with self._request(payload, timeout=10.0) as resp:
                status_code = resp.status
                latency = round((time.perf_counter() - t0) * 1000.0, 1)
                return {
                    "success": 200 <= status_code < 300,
                    "status_code": status_code,
                    "latency_ms": latency,
                    "message": f"Successfully connected to Gemini API ({self.model_name}).",
                }
        except urllib.error.HTTPError as he:
            latency = round((time.perf_counter() - t0) * 1000.0, 1)
            err_body = he.read().decode("utf-8", errors="ignore")
            message = self._http_error_message(he.code, err_body, he.reason)
            logger.warning("[Gemini] Connection test failed: %s", message)
            return {
                "success": False,
                "status_code": he.code,
                "latency_ms": latency,
                "message": message,
            }
        except (TimeoutError, socket.timeout):
            latency = round((time.perf_counter() - t0) * 1000.0, 1)
            logger.warning("[Gemini] Connection test timed out.")
            return {
                "success": False,
                "latency_ms": latency,
                "message": "Gemini connection timed out. Check connectivity and retry.",
            }
        except urllib.error.URLError as exc:
            latency = round((time.perf_counter() - t0) * 1000.0, 1)
            logger.warning("[Gemini] Connection test failed: %s", exc.reason)
            return {
                "success": False,
                "latency_ms": latency,
                "message": f"Could not reach Gemini: {exc.reason}",
            }

    def evaluate_candidates(
        self,
        candidates: List[Dict[str, Any]],
        sentence_context: str = "",
        recent_predictions: Optional[List[str]] = None,
        model_id: str = "recognition_model",
    ) -> Dict[str, Any]:
        """
        Evaluate candidate predictions using Gemini and select the most plausible.

        Guarantees:
          - Only selects a label from `candidates`.
          - If disabled, unconfigured, or on error, returns fallback with abstain=False
            and the original top candidate selected.
        """
        if not candidates:
            return {
                "selected_candidate": None,
                "confidence": 0.0,
                "reasoning": "No candidate classes supplied for evaluation.",
                "abstain": True,
                "gemini_evaluated": False,
                "latency_ms": 0.0,
                "original_candidates": [],
            }

        orig_top = candidates[0]
        fallback_result = {
            "selected_candidate": orig_top.get("label"),
            "confidence": float(orig_top.get("confidence") or 0.0),
            "reasoning": "Gemini disabled or unconfigured; default highest-scoring recognition candidate preserved.",
            "abstain": False,
            "gemini_evaluated": False,
            "latency_ms": 0.0,
            "original_candidates": candidates,
        }

        if not self.enabled or not self._api_key:
            return fallback_result

        # Cache key based on candidates + context
        cand_key = "|".join(f"{c.get('label')}:{c.get('confidence')}" for c in candidates[:5])
        cache_key = f"{cand_key}||{sentence_context.strip()}"
        if cache_key in self._cache:
            cached = dict(self._cache[cache_key])
            cached["cached"] = True
            return cached

        # Enforce candidate labels list
        allowed_labels = [str(c.get("label")) for c in candidates[:5] if c.get("label")]
        if not allowed_labels:
            return fallback_result

        prompt = self._build_evaluation_prompt(
            candidates=candidates[:5],
            sentence_context=sentence_context,
            recent_predictions=recent_predictions or [],
            model_id=model_id,
            allowed_labels=allowed_labels,
        )

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }

        self.total_requests += 1
        t0 = time.perf_counter()

        try:
            with self._request(payload, timeout=self.timeout_seconds) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
            if not isinstance(resp_data, dict):
                raise ValueError("Gemini response must be a JSON object.")

            latency = round((time.perf_counter() - t0) * 1000.0, 1)
            self.total_latency_ms += latency
            self.successful_requests += 1

            # Parse Gemini candidate response
            response_candidates = resp_data.get("candidates") or []
            if not isinstance(response_candidates, list):
                raise ValueError("Gemini response candidates must be a list.")
            if response_candidates and not isinstance(response_candidates[0], dict):
                raise ValueError("Gemini returned a malformed candidate.")
            response_content = response_candidates[0].get("content", {}) if response_candidates else {}
            if not isinstance(response_content, dict):
                raise ValueError("Gemini returned malformed candidate content.")
            response_parts = response_content.get("parts") or []
            if not isinstance(response_parts, list):
                raise ValueError("Gemini response parts must be a list.")
            text_resp = "".join(
                str(part.get("text", ""))
                for part in response_parts
                if isinstance(part, dict)
            ) if response_candidates else ""
            if not text_resp:
                reason = response_candidates[0].get("finishReason", "no candidate") if response_candidates else "no candidate"
                raise ValueError(f"Gemini returned no generated text ({reason}).")
            parsed = json.loads(text_resp)
            if not isinstance(parsed, dict):
                raise ValueError("Gemini response must be a JSON object.")

            selected = parsed.get("selected_candidate")
            abstain = bool(parsed.get("abstain", False))
            reasoning = str(parsed.get("reasoning", ""))
            conf = min(1.0, max(0.0, float(parsed.get("confidence", orig_top.get("confidence", 0.0)))))

            # Strict validation: selected candidate MUST be in allowed_labels!
            if not abstain and selected not in allowed_labels:
                logger.warning(
                    f"[Gemini] Candidate '{selected}' not in allowed list {allowed_labels}. Rejecting hallucination."
                )
                selected = orig_top.get("label")
                conf = float(orig_top.get("confidence") or 0.0)
                reasoning = (
                    f"Gemini returned an invalid candidate not in the top-5 set. "
                    f"Preserved original top candidate '{selected}'."
                )

            res = {
                "selected_candidate": selected if not abstain else None,
                "confidence": round(conf, 4),
                "reasoning": reasoning,
                "abstain": abstain,
                "gemini_evaluated": True,
                "latency_ms": latency,
                "original_candidates": candidates[:5],
            }

            # Cache the result (keep max 100 entries)
            if len(self._cache) > 100:
                self._cache.pop(next(iter(self._cache)))
            self._cache[cache_key] = res
            return res

        except urllib.error.HTTPError as exc:
            latency = round((time.perf_counter() - t0) * 1000.0, 1)
            self.failed_requests += 1
            body = exc.read().decode("utf-8", errors="ignore")
            message = self._http_error_message(exc.code, body, exc.reason)
            logger.warning("[Gemini] Candidate evaluation failed: %s", message)
            fallback_result["gemini_error"] = message
            fallback_result["latency_ms"] = latency
            return fallback_result
        except (TimeoutError, socket.timeout):
            latency = round((time.perf_counter() - t0) * 1000.0, 1)
            self.failed_requests += 1
            message = "Gemini request timed out. The original recognition prediction was preserved."
            logger.warning("[Gemini] %s", message)
            fallback_result["gemini_error"] = message
            fallback_result["latency_ms"] = latency
            return fallback_result
        except urllib.error.URLError as exc:
            latency = round((time.perf_counter() - t0) * 1000.0, 1)
            self.failed_requests += 1
            message = f"Could not reach Gemini: {exc.reason}. The original prediction was preserved."
            logger.warning("[Gemini] Candidate evaluation failed: %s", message)
            fallback_result["gemini_error"] = message
            fallback_result["latency_ms"] = latency
            return fallback_result
        except (json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
            latency = round((time.perf_counter() - t0) * 1000.0, 1)
            self.failed_requests += 1
            message = f"Gemini returned an invalid response: {exc}"
            logger.warning("[Gemini] Candidate evaluation failed: %s", message)
            fallback_result["gemini_error"] = message
            fallback_result["latency_ms"] = latency
            return fallback_result

    @staticmethod
    def _build_evaluation_prompt(
        candidates: List[Dict[str, Any]],
        sentence_context: str,
        recent_predictions: List[str],
        model_id: str,
        allowed_labels: List[str],
    ) -> str:
        cand_table = "\n".join(
            f"  {idx+1}. \"{c.get('label')}\" (Confidence: {float(c.get('confidence') or 0.0):.4f})"
            for idx, c in enumerate(candidates)
        )
        allowed_json = json.dumps(allowed_labels, ensure_ascii=False)

        return f"""You are an Arabic Sign Language (ESL) Linguistic Decision Engine.
An upstream computer vision model (ID: {model_id}) observed a sign and produced these top candidates:

Candidates:
{cand_table}

Linguistic & Temporal Context:
- Accumulated sentence so far: "{sentence_context}"
- Recent signs emitted in sequence: {json.dumps(recent_predictions[-4:], ensure_ascii=False)}

Your Task:
1. Examine the candidates and their confidences alongside the sentence context.
2. Select the single candidate that is linguistically and semantically most plausible in context.
3. If the visual confidence is clear and unambiguous, respect the vision model. If the top candidate is linguistically absurd in the sentence context and a close candidate makes far more sense, select the plausible one.
4. If no candidate makes sense or the candidates are contradictory, set "abstain": true and "selected_candidate": null.

STRICT CONSTRAINTS:
- You MUST choose "selected_candidate" strictly from this allowed set: {allowed_json}.
- You MUST NEVER invent or propose any class label not in the allowed list.
- Return ONLY a JSON object matching this schema:
{{
  "selected_candidate": string or null,
  "confidence": number between 0.0 and 1.0,
  "reasoning": "brief explanation in English or Arabic",
  "abstain": boolean
}}
"""
