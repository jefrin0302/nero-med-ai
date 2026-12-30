"""
pilot

Phase 6 (US Hospital Pilot) package for NeuroMed AI:
- Specialist clinical feedback & threshold sign-off (`specialist_feedback.py`)
- Retrospective EHR cohort evaluation & Cohen's Kappa / diagnostic delay (`retrospective_study_runner.py`)
- Silent-mode CDS Hooks shadow telemetry & workflow ROI KPIs (`shadow_telemetry.py`)
"""

from pilot.specialist_feedback import (
    SpecialistFeedbackRecord,
    SpecialistFeedbackStore,
    SpecialistSpecialty,
    build_threshold_signoff_metadata,
)
from pilot.retrospective_study_runner import (
    RetrospectiveCaseInput,
    compute_cohens_kappa,
    run_retrospective_study,
)
from pilot.shadow_telemetry import (
    ShadowCDSEvent,
    compute_pilot_workflow_kpis,
    load_shadow_cds_events,
    record_shadow_cds_event,
)

__all__ = [
    "SpecialistSpecialty",
    "SpecialistFeedbackRecord",
    "SpecialistFeedbackStore",
    "build_threshold_signoff_metadata",
    "RetrospectiveCaseInput",
    "compute_cohens_kappa",
    "run_retrospective_study",
    "ShadowCDSEvent",
    "record_shadow_cds_event",
    "load_shadow_cds_events",
    "compute_pilot_workflow_kpis",
]
