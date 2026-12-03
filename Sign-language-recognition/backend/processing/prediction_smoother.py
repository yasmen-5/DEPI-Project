"""
Per-model live prediction confirmation for streaming inference.

Top-five consensus confirms a candidate after it remains in that model's
top-five results for the configured number of consecutive inference windows.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, Optional

from backend.registry.interface import Prediction, PredictionStatus


class LivePredictionSmoother:
    """Confirm predictions independently for each model in a live session."""

    MODES = {
        "top5_consensus",
        "manual_top5_intersection",
        "same_rank_consensus",
        "rank_weighted_consensus",
        "confidence_threshold",
    }

    def __init__(
        self,
        confirmation_mode: str = "top5_consensus",
        confirmation_windows: int = 2,
        confidence_threshold: float = 0.75,
    ):
        if confirmation_mode not in self.MODES:
            raise ValueError(f"Unsupported prediction confirmation mode: {confirmation_mode}")
        self.confirmation_mode = confirmation_mode
        self.confirmation_windows = max(1, int(confirmation_windows))
        self.confidence_threshold = min(1.0, max(0.0, float(confidence_threshold)))
        self._pending: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._emitted: Dict[str, set[str]] = {}
        self._emitted_absence: Dict[str, Dict[str, int]] = {}
        self._previous_candidates: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._manual_choices: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._rank_pending: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._rank_history: Dict[str, deque[Dict[str, Dict[str, Any]]]] = {}

    def reset(self, model_id: Optional[str] = None) -> None:
        if model_id is None:
            self._pending.clear()
            self._emitted.clear()
            self._emitted_absence.clear()
            self._previous_candidates.clear()
            self._manual_choices.clear()
            self._rank_pending.clear()
            self._rank_history.clear()
        else:
            self._pending.pop(model_id, None)
            self._emitted.pop(model_id, None)
            self._emitted_absence.pop(model_id, None)
            self._previous_candidates.pop(model_id, None)
            self._manual_choices.pop(model_id, None)
            self._rank_pending.pop(model_id, None)
            self._rank_history.pop(model_id, None)

    def mark_emitted(self, model_id: str, label: str) -> None:
        """Track an accepted label so later absence can re-arm the same sign."""
        self._emitted.setdefault(model_id, set()).add(label)
        self._emitted_absence.setdefault(model_id, {}).pop(label, None)

    def rearm_emitted(self) -> None:
        """Allow repeated labels in a new segment without discarding pending support."""
        self._emitted.clear()
        self._emitted_absence.clear()

    def smooth(self, pred: Prediction) -> Prediction:
        smoothed, _ = self.smooth_with_diagnostics(pred)
        return smoothed

    def confirm_manual_candidate(
        self, model_id: str, label: str
    ) -> Optional[Dict[str, Any]]:
        """Consume a choice only if it is in this model's latest shared top-five list."""
        if self.confirmation_mode != "manual_top5_intersection":
            return None
        return self._manual_choices.get(model_id, {}).pop(label, None)

    @staticmethod
    def _candidate_list(pred: Prediction) -> list[Dict[str, Any]]:
        candidates: list[Dict[str, Any]] = []
        seen: set[str] = set()
        supplied = pred.top_candidates if isinstance(pred.top_candidates, list) else []
        for rank, candidate in enumerate(supplied[:5], start=1):
            if not isinstance(candidate, dict):
                continue
            label = candidate.get("label")
            if not isinstance(label, str) or not label or label in seen:
                continue
            normalized = dict(candidate)
            normalized["label"] = label
            try:
                normalized["rank"] = min(5, max(1, int(candidate.get("rank", rank))))
            except (TypeError, ValueError):
                normalized["rank"] = rank
            candidates.append(normalized)
            seen.add(label)

        if pred.label and pred.label not in seen:
            candidates.insert(0, {
                "label": pred.label,
                "confidence": pred.confidence,
                "rank": 1,
            })
        return candidates[:5]

    _RESERVED_EXTRA_KEYS = frozenset({"model_id", "label", "confidence", "timestamp"})

    @classmethod
    def _safe_extra(cls, extra: Any) -> Dict[str, Any]:
        """Copy extra without keys that collide with Prediction.detected() arguments."""
        return {
            key: value
            for key, value in dict(extra or {}).items()
            if key not in cls._RESERVED_EXTRA_KEYS
        }

    @staticmethod
    def _confidence(value: Any) -> Optional[float]:
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _confirmed_prediction(
        self,
        pred: Prediction,
        label: str,
        candidate: Dict[str, Any],
        votes: int,
        reason: str,
    ) -> Prediction:
        extra = self._safe_extra(pred.extra)
        extra.update({
            "confirmation_mode": self.confirmation_mode,
            "confirmation_support": votes,
            "confirmation_required": self.confirmation_windows,
            "confirmed_from_top_five": label != pred.label,
            "top_candidate": pred.label,
            "top_candidates": pred.top_candidates,
        })
        if "arabic_label" in candidate:
            extra["arabic_label"] = candidate["arabic_label"]
        if "class_id" in candidate:
            extra["class_id"] = candidate["class_id"]

        confidence = self._confidence(candidate.get("confidence"))
        if confidence is None:
            confidence = self._confidence(pred.confidence) or 0.0
        extra["confirmation_reason"] = reason
        return Prediction.detected(
            model_id=pred.model_id,
            label=label,
            confidence=confidence,
            timestamp=pred.timestamp,
            **extra,
        )

    def _pending_prediction(
        self,
        pred: Prediction,
        top_candidate: Optional[str],
        votes: int,
        reason: str,
        candidates: Optional[list[Dict[str, Any]]] = None,
        candidate_choices: Optional[list[Dict[str, Any]]] = None,
        required_votes: Optional[int] = None,
    ) -> Prediction:
        extra: Dict[str, Any] = {
            "top_candidate": top_candidate,
            "raw_confidence": self._confidence(pred.confidence),
            "evaluation_state": "pending",
            "votes": votes,
            "required_votes": (
                required_votes if required_votes is not None else self.confirmation_windows
            ),
            "confirmation_mode": self.confirmation_mode,
            "confirmation_reason": reason,
            "top_candidates": candidates if candidates is not None else pred.top_candidates,
        }
        if candidate_choices is not None:
            extra["candidate_choices"] = candidate_choices
        return Prediction.not_detected(
            model_id=pred.model_id,
            timestamp=pred.timestamp,
            **extra,
        )

    def smooth_with_diagnostics(
        self, pred: Prediction
    ) -> tuple[Prediction, Dict[str, object]]:
        if self.confirmation_mode == "confidence_threshold":
            confidence = self._confidence(pred.confidence)
            current_label = (
                pred.label
                if pred.status == PredictionStatus.DETECTED
                and pred.label
                and confidence is not None
                and confidence >= self.confidence_threshold
                else None
            )
            rearmed_labels = (
                self._update_emitted_presence(pred.model_id, current_label)
                if pred.status != PredictionStatus.ERROR
                else []
            )
            smoothed, diagnostics = self._smooth_confidence(pred)
            if rearmed_labels:
                diagnostics["rearmed_labels"] = rearmed_labels
            return smoothed, diagnostics
        if pred.status == PredictionStatus.NOT_DETECTED:
            supplied = pred.extra.get("top_candidates")
            candidates = supplied if isinstance(supplied, list) else []
            if candidates:
                first = next(
                    (
                        candidate for candidate in candidates
                        if isinstance(candidate, dict)
                        and isinstance(candidate.get("label"), str)
                        and candidate["label"]
                    ),
                    None,
                )
                if first is not None:
                    top_candidate = pred.extra.get("top_candidate")
                    if not isinstance(top_candidate, str) or not any(
                        isinstance(candidate, dict)
                        and candidate.get("label") == top_candidate
                        for candidate in candidates
                    ):
                        top_candidate = first["label"]
                    confidence = self._confidence(pred.extra.get("raw_confidence"))
                    if confidence is None:
                        confidence = self._confidence(first.get("confidence"))
                    if confidence is None:
                        confidence = 0.0
                    pred = Prediction.detected(
                        model_id=pred.model_id,
                        label=top_candidate,
                        confidence=confidence,
                        timestamp=pred.timestamp,
                        **self._safe_extra(pred.extra),
                    )
        current_label = (
            pred.label
            if pred.status == PredictionStatus.DETECTED and pred.label
            else None
        )
        rearmed_labels = (
            self._update_emitted_presence(pred.model_id, current_label)
            if pred.status != PredictionStatus.ERROR
            else []
        )
        if self.confirmation_mode == "manual_top5_intersection":
            smoothed, diagnostics = self._smooth_manual_intersection(pred)
        elif self.confirmation_mode == "same_rank_consensus":
            smoothed, diagnostics = self._smooth_same_rank(pred)
        elif self.confirmation_mode == "rank_weighted_consensus":
            smoothed, diagnostics = self._smooth_rank_weighted(pred)
        else:
            smoothed, diagnostics = self._smooth_top5(pred)
        if rearmed_labels:
            diagnostics["rearmed_labels"] = rearmed_labels
        return smoothed, diagnostics

    def _update_emitted_presence(
        self,
        model_id: str,
        current_label: Optional[str],
    ) -> list[str]:
        emitted = self._emitted.get(model_id)
        if not emitted:
            return []

        absence = self._emitted_absence.setdefault(model_id, {})
        rearmed: list[str] = []
        for label in list(emitted):
            if label == current_label:
                absence.pop(label, None)
                continue
            absence[label] = absence.get(label, 0) + 1
            if absence[label] >= self.confirmation_windows:
                emitted.remove(label)
                absence.pop(label, None)
                rearmed.append(label)

        for label in rearmed:
            self._pending.get(model_id, {}).pop(label, None)
            self._rank_pending.get(model_id, {}).pop(label, None)
            for window in self._rank_history.get(model_id, ()):
                window.pop(label, None)
        return rearmed

    def _reset_candidate_windows(self, model_id: str) -> None:
        self._pending.pop(model_id, None)
        self._previous_candidates.pop(model_id, None)
        self._manual_choices.pop(model_id, None)
        self._rank_pending.pop(model_id, None)
        self._rank_history.pop(model_id, None)

    @staticmethod
    def _not_detected_reason(pred: Prediction) -> str:
        return "inference_error" if pred.status == PredictionStatus.ERROR else "model_not_detected"

    def _smooth_manual_intersection(
        self, pred: Prediction
    ) -> tuple[Prediction, Dict[str, object]]:
        if pred.status != PredictionStatus.DETECTED or not pred.label:
            self._reset_candidate_windows(pred.model_id)
            return pred, {
                "suppressed": False,
                "reason": self._not_detected_reason(pred),
                "votes": 0,
                "required_votes": 2,
            }

        candidates = self._candidate_list(pred)
        current = {candidate["label"]: candidate for candidate in candidates}
        previous = self._previous_candidates.get(pred.model_id, {})
        choices = []
        for label, candidate in current.items():
            earlier = previous.get(label)
            if earlier is None:
                continue
            choices.append({
                **candidate,
                "previous_rank": earlier["rank"],
                "current_rank": candidate["rank"],
            })
        self._previous_candidates[pred.model_id] = current
        # Always replace: a choice from an older window must not stay selectable
        # once the consecutive top-five intersection no longer contains it.
        self._manual_choices[pred.model_id] = {
            choice["label"]: choice for choice in choices
        }

        provisional = self._pending_prediction(
            pred,
            top_candidate=pred.label,
            votes=1 if previous else 0,
            reason="manual_candidate_selection",
            candidates=candidates,
            candidate_choices=list(self._manual_choices.get(pred.model_id, {}).values()),
            required_votes=2,
        )
        available_choices = list(self._manual_choices.get(pred.model_id, {}).values())
        return provisional, {
            "suppressed": True,
            "reason": "manual_candidate_selection",
            "votes": 1 if previous else 0,
            "required_votes": 2,
            "candidate_choices": available_choices,
            "top_five_available": len(candidates) >= 5,
        }

    def _smooth_same_rank(
        self, pred: Prediction
    ) -> tuple[Prediction, Dict[str, object]]:
        if pred.status != PredictionStatus.DETECTED or not pred.label:
            self._reset_candidate_windows(pred.model_id)
            return pred, {
                "suppressed": False,
                "reason": self._not_detected_reason(pred),
                "votes": 0,
                "required_votes": self.confirmation_windows,
            }

        candidates = self._candidate_list(pred)
        current = {candidate["label"]: candidate for candidate in candidates}
        pending = self._rank_pending.setdefault(pred.model_id, {})
        emitted = self._emitted.setdefault(pred.model_id, set())

        for label in list(pending):
            candidate = current.get(label)
            if candidate is None or candidate["rank"] != pending[label]["rank"]:
                del pending[label]
            else:
                pending[label]["votes"] += 1
                pending[label]["candidate"] = candidate

        for label, candidate in current.items():
            if label not in emitted and label not in pending:
                pending[label] = {
                    "votes": 1,
                    "rank": candidate["rank"],
                    "candidate": candidate,
                }

        eligible = [
            label for label, state in pending.items()
            if state["votes"] >= self.confirmation_windows and label in current
        ]
        if eligible:
            label = min(
                eligible,
                key=lambda item: (
                    current[item]["rank"],
                    -pending[item]["votes"],
                ),
            )
            state = pending.pop(label)
            self.mark_emitted(pred.model_id, label)
            confirmed = self._confirmed_prediction(
                pred, label, current[label], state["votes"], "same_rank_consensus_met"
            )
            return confirmed, {
                "suppressed": False,
                "reason": "same_rank_consensus_met",
                "votes": state["votes"],
                "required_votes": self.confirmation_windows,
                "confirmed_label": label,
                "confirmed_rank": current[label]["rank"],
            }

        top_votes = pending.get(pred.label, {}).get("votes", 0)
        provisional = self._pending_prediction(
            pred,
            pred.label,
            top_votes,
            "insufficient_same_rank_support",
            candidates,
        )
        return provisional, {
            "suppressed": True,
            "reason": "insufficient_same_rank_support",
            "votes": top_votes,
            "required_votes": self.confirmation_windows,
            "top_five_available": len(candidates) >= 5,
        }

    def _smooth_rank_weighted(
        self, pred: Prediction
    ) -> tuple[Prediction, Dict[str, object]]:
        if pred.status != PredictionStatus.DETECTED or not pred.label:
            self._reset_candidate_windows(pred.model_id)
            return pred, {
                "suppressed": False,
                "reason": self._not_detected_reason(pred),
                "votes": 0,
                "required_votes": self.confirmation_windows,
            }

        candidates = self._candidate_list(pred)
        current = {candidate["label"]: candidate for candidate in candidates}
        history = self._rank_history.setdefault(
            pred.model_id, deque(maxlen=self.confirmation_windows)
        )
        history.append(current)
        emitted = self._emitted.setdefault(pred.model_id, set())

        scores: Dict[str, int] = {}
        votes: Dict[str, int] = {}
        for window in history:
            for label, candidate in window.items():
                scores[label] = scores.get(label, 0) + max(1, 6 - candidate["rank"])
                votes[label] = votes.get(label, 0) + 1

        eligible = [
            label for label in current
            if label not in emitted and votes.get(label, 0) >= self.confirmation_windows
        ]
        if eligible:
            label = max(
                eligible,
                key=lambda item: (
                    scores[item],
                    votes[item],
                    -current[item]["rank"],
                ),
            )
            self.mark_emitted(pred.model_id, label)
            confirmed = self._confirmed_prediction(
                pred, label, current[label], votes[label], "rank_weighted_consensus_met"
            )
            confirmed.extra["rank_consistency_score"] = scores[label]
            return confirmed, {
                "suppressed": False,
                "reason": "rank_weighted_consensus_met",
                "votes": votes[label],
                "required_votes": self.confirmation_windows,
                "confirmed_label": label,
                "confirmed_rank": current[label]["rank"],
                "rank_consistency_score": scores[label],
            }

        return self._pending_prediction(
            pred,
            pred.label,
            votes.get(pred.label, 0),
            "insufficient_rank_weighted_support",
            candidates,
        ), {
            "suppressed": True,
            "reason": "insufficient_rank_weighted_support",
            "votes": votes.get(pred.label, 0),
            "required_votes": self.confirmation_windows,
            "rank_consistency_scores": scores,
            "top_five_available": len(candidates) >= 5,
        }

    def _smooth_confidence(
        self, pred: Prediction
    ) -> tuple[Prediction, Dict[str, object]]:
        confidence = self._confidence(pred.confidence)
        if pred.status != PredictionStatus.DETECTED or not pred.label:
            reason = "inference_error" if pred.status == PredictionStatus.ERROR else "model_not_detected"
            return pred, {
                "suppressed": False,
                "reason": reason,
                "votes": 0,
                "required_votes": 1,
            }

        if confidence is not None and confidence >= self.confidence_threshold:
            self.mark_emitted(pred.model_id, pred.label)
            return pred, {
                "suppressed": False,
                "reason": "confidence_threshold_met",
                "votes": 1,
                "required_votes": 1,
            }

        pending = self._pending_prediction(
            pred,
            top_candidate=pred.label,
            votes=0,
            reason="confidence_below_threshold",
        )
        return pending, {
            "suppressed": True,
            "reason": "confidence_below_threshold",
            "votes": 0,
            "required_votes": 1,
        }

    def _smooth_top5(
        self, pred: Prediction
    ) -> tuple[Prediction, Dict[str, object]]:
        pending = self._pending.setdefault(pred.model_id, {})
        emitted = self._emitted.setdefault(pred.model_id, set())

        if pred.status != PredictionStatus.DETECTED or not pred.label:
            self._reset_candidate_windows(pred.model_id)
            reason = self._not_detected_reason(pred)
            return pred, {
                "suppressed": False,
                "reason": reason,
                "votes": 0,
                "required_votes": self.confirmation_windows,
            }

        candidates = self._candidate_list(pred)
        current = {candidate["label"]: candidate for candidate in candidates}

        # A candidate's support must be consecutive and remain in this model's top five.
        for label in list(pending):
            if label not in current:
                del pending[label]
            else:
                pending[label]["votes"] += 1
                pending[label]["candidate"] = current[label]

        if pred.label not in emitted and pred.label not in pending:
            top_candidate = current.get(pred.label, {
                "label": pred.label,
                "confidence": pred.confidence,
                "rank": 1,
            })
            pending[pred.label] = {
                "votes": 1,
                "candidate": top_candidate,
            }

        eligible = [
            label for label, state in pending.items()
            if state["votes"] >= self.confirmation_windows and label in current
        ]
        if eligible:
            # Dict insertion order gives earlier top-label candidates priority.
            label = eligible[0]
            state = pending.pop(label)
            self.mark_emitted(pred.model_id, label)
            confirmed = self._confirmed_prediction(
                pred,
                label,
                current[label],
                state["votes"],
                "top5_consensus_met",
            )
            return confirmed, {
                "suppressed": False,
                "reason": "top5_consensus_met",
                "votes": state["votes"],
                "required_votes": self.confirmation_windows,
                "confirmed_label": label,
            }

        top_votes = pending.get(pred.label, {}).get("votes", 0)
        reason = "already_confirmed_in_sequence" if pred.label in emitted else "insufficient_top5_support"
        provisional = self._pending_prediction(
            pred,
            top_candidate=pred.label,
            votes=top_votes,
            reason=reason,
            candidates=candidates,
        )
        return provisional, {
            "suppressed": True,
            "reason": reason,
            "votes": top_votes,
            "required_votes": self.confirmation_windows,
            "top_five_available": len(candidates) >= 5,
        }