"""
pilot/retrospective_study_runner.py

Retrospective Enriched EHR Cohort Evaluation Engine for Phase 6 US Pilot.
Processes de-identified FHIR R4 Bundles or tabular patient records, computes
Cohen's Kappa concordance against specialist chart adjudication, measures
historical diagnostic delay (days from index abnormal lab/symptom to confirmed
diagnosis), and emits a structured study summary.
"""

from __future__ import annotations

from datetime import datetime
from statistics import mean, median
from typing import Any, Dict, List, Optional, Sequence, Union

from pydantic import BaseModel, ConfigDict

from clinical_safety import AlertSeverity, evaluate_clinical_safety
from clinical_schema import PatientClinicalSchema, evaluate_leipzig_score, load_clinical_thresholds
from fhir_integration.fhir_r4_mapper import fhir_bundle_to_patient_schema
from validation.external_validation import FrozenEnsembleRunner, compute_classification_and_calibration_metrics


class RetrospectiveCaseInput(BaseModel):
    """De-identified retrospective chart record (FHIR Bundle or tabular dict)."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    adjudicated_wd_label: int  # 1 = confirmed Wilson disease, 0 = mimic/control
    first_index_abnormal_date: Optional[str] = None  # YYYY-MM-DD
    clinical_diagnosis_date: Optional[str] = None    # YYYY-MM-DD
    fhir_bundle: Optional[Dict[str, Any]] = None
    patient_data: Optional[Dict[str, Any]] = None


def compute_cohens_kappa(y_rater1: Sequence[int], y_rater2: Sequence[int]) -> float:
    """Computes binary Cohen's Kappa inter-rater concordance."""
    if len(y_rater1) != len(y_rater2) or len(y_rater1) == 0:
        raise ValueError("Rater arrays must be non-empty and equal length.")
    n = len(y_rater1)
    tp = sum(1 for a, b in zip(y_rater1, y_rater2) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(y_rater1, y_rater2) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y_rater1, y_rater2) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_rater1, y_rater2) if a == 1 and b == 0)

    po = (tp + tn) / n
    r1_pos = (tp + fn) / n
    r1_neg = (tn + fp) / n
    r2_pos = (tp + fp) / n
    r2_neg = (tn + fn) / n
    pe = (r1_pos * r2_pos) + (r1_neg * r2_neg)

    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


def _parse_iso_date(date_str: Optional[str]) -> Optional[datetime]:
    if not date_str:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(date_str.strip()[:10], fmt)
        except ValueError:
            continue
    return None


def run_retrospective_study(
    cases: Sequence[Union[Dict[str, Any], RetrospectiveCaseInput]],
    use_ml_ensemble: bool = False,
    thresholds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Executes retrospective study evaluation across an enriched EHR cohort.
    Returns Cohen's Kappa, diagnostic accuracy metrics, historical diagnostic delay
    statistics, safety catch counts, and per-case trace.
    """
    cfg = thresholds or load_clinical_thresholds()
    parsed_cases = [
        c if isinstance(c, RetrospectiveCaseInput) else RetrospectiveCaseInput.model_validate(c)
        for c in cases
    ]

    ml_runner = FrozenEnsembleRunner() if use_ml_ensemble else None
    schemas: List[PatientClinicalSchema] = []
    for c in parsed_cases:
        if c.fhir_bundle is not None:
            schema, _ = fhir_bundle_to_patient_schema(c.fhir_bundle, thresholds=cfg)
        elif c.patient_data is not None:
            schema = PatientClinicalSchema.from_legacy_dict(c.patient_data, thresholds=cfg)
        else:
            raise ValueError(f"Case '{c.case_id}' must provide either fhir_bundle or patient_data.")
        schemas.append(schema)

    if ml_runner is not None:
        ml_probs, _, _ = ml_runner.predict_batch([s.to_ml_feature_dict() for s in schemas])
    else:
        ml_probs = [None] * len(schemas)

    y_true: List[int] = []
    y_sys_pred: List[int] = []
    y_sys_prob: List[float] = []
    historical_delays: List[int] = []
    potential_days_saved: List[int] = []
    safety_catches_total = 0
    per_case_results: List[Dict[str, Any]] = []

    for c, schema, ml_p in zip(parsed_cases, schemas, ml_probs):
        ml_val = float(ml_p) if ml_p is not None else None
        leipzig_res = evaluate_leipzig_score(schema, thresholds=cfg)
        safety_res = evaluate_clinical_safety(
            schema,
            leipzig_result=leipzig_res,
            ml_probability=ml_val,
            thresholds=cfg,
        )

        # System diagnostic classification (Phase 1 Leipzig + Phase 2 Wilson-specific ALF/Korman + optional ML)
        if leipzig_res.confirmed_leipzig_score >= 4 or safety_res.alf_assessment.korman_dual_positive:
            sys_pred = 1
            sys_prob = max(ml_val or 0.0, 0.90)
        elif safety_res.alf_assessment.alf_triggered and leipzig_res.confirmed_leipzig_score >= 2:
            sys_pred = 1
            sys_prob = max(ml_val or 0.0, 0.85)
        elif ml_val is not None:
            sys_pred = int(ml_val >= 0.50)
            sys_prob = ml_val
        else:
            sys_pred = 0
            sys_prob = min(0.45, max(0.05, leipzig_res.confirmed_leipzig_score * 0.12))

        y_true.append(int(c.adjudicated_wd_label))
        y_sys_pred.append(sys_pred)
        y_sys_prob.append(sys_prob)

        crit_or_warn = [
            a.alert_id for a in safety_res.alerts
            if a.severity in (AlertSeverity.CRITICAL, AlertSeverity.WARNING)
        ]
        if crit_or_warn:
            safety_catches_total += 1

        delay_days: Optional[int] = None
        saved_days: Optional[int] = None
        if int(c.adjudicated_wd_label) == 1:
            d_idx = _parse_iso_date(c.first_index_abnormal_date)
            d_dx = _parse_iso_date(c.clinical_diagnosis_date)
            if d_idx and d_dx and d_dx >= d_idx:
                delay_days = (d_dx - d_idx).days
                historical_delays.append(delay_days)
                if sys_pred == 1 or leipzig_res.confirmed_leipzig_score >= 3 or safety_res.alf_assessment.korman_dual_positive:
                    saved_days = delay_days
                    potential_days_saved.append(saved_days)

        per_case_results.append(
            {
                "case_id": c.case_id,
                "adjudicated_wd_label": int(c.adjudicated_wd_label),
                "system_prediction": sys_pred,
                "confirmed_leipzig_score": leipzig_res.confirmed_leipzig_score,
                "unassessed_domains": leipzig_res.unassessed_domains,
                "effective_risk_tier": safety_res.safe_response_envelope.effective_risk_tier,
                "safety_alert_ids": crit_or_warn,
                "historical_delay_days": delay_days,
                "potential_days_saved": saved_days,
            }
        )

    kappa = compute_cohens_kappa(y_true, y_sys_pred)
    metrics = compute_classification_and_calibration_metrics(y_true, y_sys_prob, y_pred=y_sys_pred)

    return {
        "n_cases": len(parsed_cases),
        "cohens_kappa": round(kappa, 4),
        "percent_agreement": round(metrics["accuracy"], 4) if metrics["accuracy"] is not None else None,
        "classification_metrics": metrics,
        "diagnostic_delay_stats": {
            "n_wd_cases_with_dates": len(historical_delays),
            "median_historical_delay_days": float(median(historical_delays)) if historical_delays else None,
            "mean_historical_delay_days": round(float(mean(historical_delays)), 2) if historical_delays else None,
            "n_wd_cases_flagged_at_index": len(potential_days_saved),
            "median_potential_days_saved": float(median(potential_days_saved)) if potential_days_saved else None,
        },
        "cases_with_safety_alerts": safety_catches_total,
        "per_case_results": per_case_results,
    }
