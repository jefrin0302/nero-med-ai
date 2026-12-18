"""
pilot/shadow_telemetry.py

Silent-Mode Shadow Deployment Telemetry & Workflow ROI Metrics Engine
for Phase 6 US Hospital Pilot.
Never stores raw patient identifiers (hashes via HMAC-SHA256 blind index).
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from clinical_safety import AlertSeverity, ClinicalSafetyResult
from clinical_schema import LeipzigEvaluationResult
from security.phi_encryption import compute_mrn_blind_index


DEFAULT_SHADOW_LOG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "logs",
    "pilot_shadow_cds.jsonl",
)


class ShadowCDSEvent(BaseModel):
    """De-identified telemetry event emitted by CDS Hooks in shadow or live mode."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(default_factory=lambda: f"shd-{uuid.uuid4().hex[:12]}")
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    hook: str
    patient_id_hash: Optional[str] = None
    shadow_mode: bool = True
    would_have_fired_cards: int = 0
    highest_indicator: Optional[str] = None
    confirmed_leipzig_score: int = 0
    completeness_ratio: float = 0.0
    assessed_domains_count: int = 0
    safety_catches: List[str] = Field(default_factory=list)


def _extract_safety_catches(safety_result: ClinicalSafetyResult) -> List[str]:
    catches: List[str] = []
    alert_ids = {a.alert_id for a in safety_result.alerts if a.severity in (AlertSeverity.CRITICAL, AlertSeverity.WARNING)}
    if safety_result.alf_assessment.alf_triggered or safety_result.alf_assessment.korman_dual_positive or any(
        aid.startswith("KORMAN_") or aid.startswith("ALF_") or aid.startswith("NEW_WILSON_INDEX_")
        for aid in alert_ids
    ):
        catches.append("ALF_KORMAN")
    if safety_result.neurological_safety.paradoxical_worsening_triggered:
        catches.append("D_PENICILLAMINE_PARADOXICAL_WORSENING")
    if safety_result.treatment_monitoring_assessment.ncc_status in (
        "OVER_DEPLETION_LOW",
        "BORDERLINE_ELEVATED",
        "UNDERTREATMENT_ELEVATED",
    ) or any(aid.startswith("NCC_") or aid.startswith("TX_URINARY_COPPER_") for aid in alert_ids):
        catches.append("NCC_OUT_OF_RANGE")
    if safety_result.treatment_monitoring_assessment.toxicity_flags:
        catches.append("TOXICITY")
    if safety_result.specimen_quality_warnings:
        catches.append("SPECIMEN_QUALITY")
    return catches


def record_shadow_cds_event(
    hook: str,
    patient_id: Optional[str],
    shadow_mode: bool,
    candidate_cards: Sequence[Dict[str, Any]],
    leipzig_result: LeipzigEvaluationResult,
    safety_result: ClinicalSafetyResult,
    log_path: Optional[str] = None,
) -> ShadowCDSEvent:
    """Records a de-identified CDS Hooks shadow telemetry event to JSONL."""
    indicators = [c.get("indicator") for c in candidate_cards if c.get("indicator")]
    highest: Optional[str] = None
    for lvl in ("critical", "warning", "info"):
        if lvl in indicators:
            highest = lvl
            break

    event = ShadowCDSEvent(
        hook=hook,
        patient_id_hash=compute_mrn_blind_index(patient_id) if patient_id else None,
        shadow_mode=shadow_mode,
        would_have_fired_cards=len(candidate_cards),
        highest_indicator=highest,
        confirmed_leipzig_score=leipzig_result.confirmed_leipzig_score,
        completeness_ratio=leipzig_result.completeness_ratio,
        assessed_domains_count=len(leipzig_result.assessed_domains),
        safety_catches=_extract_safety_catches(safety_result),
    )

    target_path = log_path or os.environ.get("PILOT_SHADOW_LOG_PATH") or DEFAULT_SHADOW_LOG_PATH
    parent = os.path.dirname(os.path.abspath(target_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(target_path, "a", encoding="utf-8") as fh:
        fh.write(event.model_dump_json() + "\n")
    return event


def load_shadow_cds_events(log_path: Optional[str] = None) -> List[ShadowCDSEvent]:
    target_path = log_path or os.environ.get("PILOT_SHADOW_LOG_PATH") or DEFAULT_SHADOW_LOG_PATH
    if not os.path.exists(target_path):
        return []
    events: List[ShadowCDSEvent] = []
    with open(target_path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                events.append(ShadowCDSEvent.model_validate_json(s))
    return events


def compute_pilot_workflow_kpis(
    events: Optional[Sequence[ShadowCDSEvent]] = None,
    log_path: Optional[str] = None,
    minutes_saved_per_flagged_chart: float = 12.0,
    minutes_saved_per_unflagged_review: float = 2.0,
) -> Dict[str, Any]:
    """
    Computes operational workflow ROI and alert-fatigue KPIs from shadow CDS events.
    """
    ev_list = list(events) if events is not None else load_shadow_cds_events(log_path=log_path)
    total = len(ev_list)
    if total == 0:
        return {
            "total_hook_invocations": 0,
            "events_with_alerts": 0,
            "alert_firing_rate": 0.0,
            "critical_alert_rate": 0.0,
            "mean_completeness_ratio": 0.0,
            "workup_completeness_lift_eligible": 0,
            "safety_catches": {
                "total_events_with_catches": 0,
                "ALF_KORMAN": 0,
                "D_PENICILLAMINE_PARADOXICAL_WORSENING": 0,
                "NCC_OUT_OF_RANGE": 0,
                "TOXICITY": 0,
                "SPECIMEN_QUALITY": 0,
            },
            "estimated_chart_review_minutes_saved": 0.0,
            "estimated_chart_review_hours_saved": 0.0,
        }

    flagged = sum(1 for e in ev_list if e.would_have_fired_cards > 0)
    critical = sum(1 for e in ev_list if e.highest_indicator == "critical")
    unflagged = total - flagged

    catches_counts = {
        "ALF_KORMAN": sum(1 for e in ev_list if "ALF_KORMAN" in e.safety_catches),
        "D_PENICILLAMINE_PARADOXICAL_WORSENING": sum(
            1 for e in ev_list if "D_PENICILLAMINE_PARADOXICAL_WORSENING" in e.safety_catches
        ),
        "NCC_OUT_OF_RANGE": sum(1 for e in ev_list if "NCC_OUT_OF_RANGE" in e.safety_catches),
        "TOXICITY": sum(1 for e in ev_list if "TOXICITY" in e.safety_catches),
        "SPECIMEN_QUALITY": sum(1 for e in ev_list if "SPECIMEN_QUALITY" in e.safety_catches),
    }
    total_with_catches = sum(1 for e in ev_list if e.safety_catches)
    lift_eligible = sum(1 for e in ev_list if e.would_have_fired_cards > 0 and e.assessed_domains_count < 7)

    mins_saved = (flagged * minutes_saved_per_flagged_chart) + (unflagged * minutes_saved_per_unflagged_review)

    return {
        "total_hook_invocations": total,
        "events_with_alerts": flagged,
        "alert_firing_rate": round(flagged / total, 4),
        "critical_alert_rate": round(critical / total, 4),
        "mean_completeness_ratio": round(float(mean(e.completeness_ratio for e in ev_list)), 4),
        "workup_completeness_lift_eligible": lift_eligible,
        "safety_catches": {
            "total_events_with_catches": total_with_catches,
            **catches_counts,
        },
        "estimated_chart_review_minutes_saved": round(mins_saved, 2),
        "estimated_chart_review_hours_saved": round(mins_saved / 60.0, 2),
    }
