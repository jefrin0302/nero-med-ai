"""
pilot/specialist_feedback.py

Structured Specialist Feedback & Threshold Sign-Off Tracker for Phase 6 US Pilot.
Captures Hepatology, Neurology, Pediatric GI, Laboratory Medicine, and Medical
Genetics evaluations, computes concordance and alert-fatigue Likert metrics, and
generates specialist sign-off governance blocks for `config/clinical_thresholds.yaml`.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from enum import Enum
from statistics import mean
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


DEFAULT_FEEDBACK_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "logs",
    "pilot_specialist_feedback.jsonl",
)


class SpecialistSpecialty(str, Enum):
    HEPATOLOGY = "HEPATOLOGY"
    NEUROLOGY = "NEUROLOGY"
    PEDIATRIC_GI = "PEDIATRIC_GI"
    LABORATORY_MEDICINE = "LABORATORY_MEDICINE"
    MEDICAL_GENETICS = "MEDICAL_GENETICS"


class SpecialistFeedbackRecord(BaseModel):
    """Structured review rubric capture for an individual pilot case."""

    model_config = ConfigDict(extra="forbid")

    feedback_id: str = Field(default_factory=lambda: f"fb-{uuid.uuid4().hex[:12]}")
    case_id: str
    reviewer_id: str
    reviewer_name: str
    credentials: Optional[str] = Field(default=None)
    institution: Optional[str] = Field(default=None)
    specialty: SpecialistSpecialty
    leipzig_concordant: bool
    safety_alerts_appropriate: bool
    clinical_action_would_change: bool = False
    alert_fatigue_likert: int = Field(..., ge=1, le=5, description="1=excessive alert fatigue, 5=optimal signal-to-noise")
    usability_likert: int = Field(..., ge=1, le=5, description="1=poor usability, 5=optimal workflow fit")
    threshold_signoff_approved: bool = False
    comments: Optional[str] = None
    recorded_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def build_threshold_signoff_metadata(
    clinician_name: str,
    credentials: str,
    specialty: Union[str, SpecialistSpecialty],
    institution: str,
    sign_off_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Builds a specialist governance sign-off block compatible with `config/clinical_thresholds.yaml`."""
    spec_str = specialty.value if isinstance(specialty, SpecialistSpecialty) else str(specialty)
    return {
        "review_status": "CLINICIAN_APPROVED",
        "reviewed_by": {
            "clinician_name": clinician_name,
            "credentials": credentials,
            "specialty": spec_str,
            "institution": institution,
            "sign_off_date": sign_off_date or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        },
    }


class SpecialistFeedbackStore:
    """JSONL-backed store for specialist pilot feedback and concordance metrics."""

    def __init__(self, storage_path: Optional[str] = None):
        self.storage_path = storage_path or os.environ.get("PILOT_FEEDBACK_PATH") or DEFAULT_FEEDBACK_PATH

    def record_feedback(self, record: Union[Dict[str, Any], SpecialistFeedbackRecord]) -> SpecialistFeedbackRecord:
        validated = (
            record
            if isinstance(record, SpecialistFeedbackRecord)
            else SpecialistFeedbackRecord.model_validate(record)
        )
        parent = os.path.dirname(os.path.abspath(self.storage_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.storage_path, "a", encoding="utf-8") as fh:
            fh.write(validated.model_dump_json() + "\n")
        return validated

    def list_feedback(self) -> List[SpecialistFeedbackRecord]:
        if not os.path.exists(self.storage_path):
            return []
        records: List[SpecialistFeedbackRecord] = []
        with open(self.storage_path, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    records.append(SpecialistFeedbackRecord.model_validate_json(s))
        return records

    def compute_feedback_summary(self) -> Dict[str, Any]:
        records = self.list_feedback()
        n = len(records)
        if n == 0:
            return {
                "total_reviews": 0,
                "leipzig_concordance_rate": None,
                "safety_appropriateness_rate": None,
                "action_change_rate": None,
                "mean_alert_fatigue_likert": None,
                "mean_usability_likert": None,
                "threshold_signoff_count": 0,
                "by_specialty": {},
            }

        by_spec: Dict[str, Dict[str, Any]] = {}
        for spec in {r.specialty.value for r in records}:
            sub = [r for r in records if r.specialty.value == spec]
            by_spec[spec] = {
                "count": len(sub),
                "leipzig_concordance_rate": round(sum(1 for r in sub if r.leipzig_concordant) / len(sub), 4),
                "safety_appropriateness_rate": round(sum(1 for r in sub if r.safety_alerts_appropriate) / len(sub), 4),
                "mean_alert_fatigue_likert": round(mean(r.alert_fatigue_likert for r in sub), 3),
                "mean_usability_likert": round(mean(r.usability_likert for r in sub), 3),
            }

        return {
            "total_reviews": n,
            "leipzig_concordance_rate": round(sum(1 for r in records if r.leipzig_concordant) / n, 4),
            "safety_appropriateness_rate": round(sum(1 for r in records if r.safety_alerts_appropriate) / n, 4),
            "action_change_rate": round(sum(1 for r in records if r.clinical_action_would_change) / n, 4),
            "mean_alert_fatigue_likert": round(mean(r.alert_fatigue_likert for r in records), 3),
            "mean_usability_likert": round(mean(r.usability_likert for r in records), 3),
            "threshold_signoff_count": sum(1 for r in records if r.threshold_signoff_approved),
            "by_specialty": by_spec,
        }
