"""
fhir_integration/cds_hooks.py

HL7 CDS Hooks 2.0 Discovery & Hook Execution + SMART on FHIR Discovery
for NeuroMed AI.

Implements:
- `GET /.well-known/smart-configuration`
- `GET /cds-services`
- `POST /cds-services/neuromed-patient-view` (`patient-view`)
- `POST /cds-services/neuromed-order-select` (`order-select`)

Alert Fatigue Governance:
- Suppresses cards (`{"cards": []}`) when no clinical/safety action is warranted
  (e.g., healthy patient with Leipzig <= 1 and zero CRITICAL/WARNING alerts).
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List, Optional

from clinical_safety import AlertSeverity, evaluate_clinical_safety
from clinical_schema import (
    ClinicalStatus,
    PatientClinicalSchema,
    TreatmentRegimen,
    evaluate_leipzig_score,
    load_clinical_thresholds,
)
from fhir_integration.fhir_r4_mapper import _match_rxnorm_or_term, fhir_bundle_to_patient_schema
from fhir_integration.unit_converter import load_terminology_mappings
from pilot.shadow_telemetry import record_shadow_cds_event


def _resolve_shadow_mode(shadow_mode: Optional[bool]) -> bool:
    if shadow_mode is not None:
        return bool(shadow_mode)
    return os.environ.get("PILOT_SHADOW_MODE", "false").strip().lower() in ("true", "1", "yes")


def get_smart_configuration(base_url: str = "http://localhost:5000") -> Dict[str, Any]:
    """Returns SMART App Launch v2 well-known discovery metadata."""
    base = base_url.rstrip("/")
    return {
        "authorization_endpoint": f"{base}/oauth/authorize",
        "token_endpoint": f"{base}/oauth/token",
        "capabilities": [
            "launch-ehr",
            "launch-standalone",
            "client-public",
            "client-confidential-symmetric",
            "context-ehr-patient",
            "permission-patient",
            "sso-openid-connect",
        ],
        "scopes_supported": [
            "launch",
            "launch/patient",
            "openid",
            "fhirUser",
            "offline_access",
            "patient/Patient.read",
            "patient/Observation.read",
            "patient/Condition.read",
            "patient/MedicationStatement.read",
            "patient/DiagnosticReport.read",
            "patient/RiskAssessment.write",
        ],
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "code_challenge_methods_supported": ["S256"],
    }


def get_cds_services_discovery() -> Dict[str, Any]:
    """Returns HL7 CDS Hooks 2.0 service discovery payload."""
    return {
        "services": [
            {
                "id": "neuromed-patient-view",
                "hook": "patient-view",
                "title": "NeuroMed AI Wilson Disease Diagnostic & Safety Review",
                "description": (
                    "Evaluates EASL/AASLD 7-domain Leipzig criteria, Acute Liver Failure / "
                    "New Wilson Index, Korman ratios, and treatment monitoring safety alerts. "
                    "Suppresses cards when no clinical action is warranted."
                ),
                "prefetch": {
                    "patient": "Patient/{{context.patientId}}",
                    "observations": "Observation?patient={{context.patientId}}",
                    "conditions": "Condition?patient={{context.patientId}}",
                    "medications": "MedicationStatement?patient={{context.patientId}}",
                    "reports": "DiagnosticReport?patient={{context.patientId}}",
                },
            },
            {
                "id": "neuromed-order-select",
                "hook": "order-select",
                "title": "NeuroMed AI Chelator & Pharmacotherapy Safety Guard",
                "description": (
                    "Screens draft MedicationRequest orders (e.g., D-penicillamine, trientine, zinc) "
                    "against neurological phenotype and renal/hematologic toxicity contraindications."
                ),
                "prefetch": {
                    "patient": "Patient/{{context.patientId}}",
                    "observations": "Observation?patient={{context.patientId}}",
                    "conditions": "Condition?patient={{context.patientId}}",
                    "medications": "MedicationStatement?patient={{context.patientId}}",
                },
            },
        ]
    }


def _extract_bundle_from_cds_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Assembles a unified FHIR R4 Bundle from CDS Hooks `prefetch` and optional `bundle`."""
    entries: List[Dict[str, Any]] = []
    prefetch = payload.get("prefetch") or {}
    if isinstance(prefetch, dict):
        for val in prefetch.values():
            if not isinstance(val, dict):
                continue
            if val.get("resourceType") == "Bundle":
                for ent in val.get("entry", []) or []:
                    if isinstance(ent, dict) and isinstance(ent.get("resource"), dict):
                        entries.append({"resource": ent["resource"]})
            elif "resourceType" in val:
                entries.append({"resource": val})
    if isinstance(payload.get("bundle"), dict):
        for ent in payload["bundle"].get("entry", []) or []:
            if isinstance(ent, dict) and isinstance(ent.get("resource"), dict):
                entries.append({"resource": ent["resource"]})
    return {"resourceType": "Bundle", "type": "collection", "entry": entries}


def _make_cds_card(
    summary: str,
    detail: str,
    indicator: str,
    patient_id: Optional[str],
    smart_launch_base_url: str,
) -> Dict[str, Any]:
    launch_url = f"{smart_launch_base_url.rstrip('/')}/about"
    if patient_id:
        launch_url = f"{launch_url}?patientId={patient_id}"
    return {
        "uuid": str(uuid.uuid4()),
        "summary": summary[:140],
        "detail": detail,
        "indicator": indicator,
        "source": {
            "label": "NeuroMed AI Wilson Disease CDSS",
            "url": smart_launch_base_url.rstrip("/"),
        },
        "links": [
            {
                "label": "Open NeuroMed AI Clinical Assessment",
                "url": launch_url,
                "type": "smart",
            }
        ],
    }


def handle_patient_view_hook(
    request_payload: Dict[str, Any],
    smart_launch_base_url: str = "http://localhost:5000",
    ml_probability: Optional[float] = None,
    shadow_mode: Optional[bool] = None,
    shadow_log_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes `patient-view` CDS Hook.
    Emits actionable cards only when safety alerts (`CRITICAL`/`WARNING`) or
    Leipzig >= 2 criteria warrant clinical attention; returns `{"cards": []}` otherwise.
    """
    if not isinstance(request_payload, dict) or "context" not in request_payload:
        raise ValueError("Invalid CDS Hooks payload: missing 'context'.")

    context = request_payload.get("context") or {}
    patient_id = context.get("patientId")
    cfg = load_clinical_thresholds()
    bundle = _extract_bundle_from_cds_request(request_payload)
    patient_schema, _ = fhir_bundle_to_patient_schema(bundle, thresholds=cfg)

    leipzig_res = evaluate_leipzig_score(patient_schema, thresholds=cfg)
    safety_res = evaluate_clinical_safety(
        patient_schema,
        leipzig_result=leipzig_res,
        ml_probability=ml_probability,
        thresholds=cfg,
    )

    cards: List[Dict[str, Any]] = []
    critical_alerts = [a for a in safety_res.alerts if a.severity == AlertSeverity.CRITICAL]
    warning_alerts = [a for a in safety_res.alerts if a.severity == AlertSeverity.WARNING]

    if critical_alerts:
        top = critical_alerts[0]
        detail_lines = [
            f"[{a.severity.value}] {a.title}: {a.message} Action: {a.recommended_action}"
            for a in critical_alerts
        ]
        detail_lines.append(
            f"Confirmed Leipzig Score: {leipzig_res.confirmed_leipzig_score} "
            f"(Unassessed domains: {', '.join(leipzig_res.unassessed_domains) or 'None'})."
        )
        cards.append(
            _make_cds_card(
                summary=top.title,
                detail="\n".join(detail_lines),
                indicator="critical",
                patient_id=patient_id,
                smart_launch_base_url=smart_launch_base_url,
            )
        )
    elif warning_alerts or leipzig_res.confirmed_leipzig_score >= 4:
        summary = (
            warning_alerts[0].title
            if warning_alerts
            else f"Wilson Disease Leipzig Score = {leipzig_res.confirmed_leipzig_score} (>= 4)"
        )
        detail_parts = [
            f"[{a.severity.value}] {a.title}: {a.message} Action: {a.recommended_action}"
            for a in warning_alerts
        ]
        detail_parts.append(
            f"Leipzig Score: {leipzig_res.confirmed_leipzig_score} ({leipzig_res.diagnostic_label}). "
            f"Unassessed domains: {', '.join(leipzig_res.unassessed_domains) or 'None'}."
        )
        cards.append(
            _make_cds_card(
                summary=summary,
                detail="\n".join(detail_parts),
                indicator="warning",
                patient_id=patient_id,
                smart_launch_base_url=smart_launch_base_url,
            )
        )
    elif 2 <= leipzig_res.confirmed_leipzig_score <= 3:
        cards.append(
            _make_cds_card(
                summary=f"Probable Wilson Disease Workup Recommended (Leipzig = {leipzig_res.confirmed_leipzig_score})",
                detail=(
                    f"Confirmed Leipzig score is {leipzig_res.confirmed_leipzig_score} (probable). "
                    f"Complete unassessed domains: {', '.join(leipzig_res.unassessed_domains) or 'None'}."
                ),
                indicator="info",
                patient_id=patient_id,
                smart_launch_base_url=smart_launch_base_url,
            )
        )

    # Otherwise: Leipzig <= 1 and zero CRITICAL/WARNING alerts -> suppress cards ([]) to avoid alert fatigue
    is_shadow = _resolve_shadow_mode(shadow_mode)
    effective_log_path = shadow_log_path or os.environ.get("PILOT_SHADOW_LOG_PATH")
    if is_shadow or effective_log_path:
        record_shadow_cds_event(
            hook="patient-view",
            patient_id=str(patient_id) if patient_id is not None else "unknown",
            shadow_mode=is_shadow,
            candidate_cards=cards,
            leipzig_result=leipzig_res,
            safety_result=safety_res,
            log_path=effective_log_path,
        )
    if is_shadow:
        return {"cards": []}
    return {"cards": cards}


def handle_order_select_hook(
    request_payload: Dict[str, Any],
    smart_launch_base_url: str = "http://localhost:5000",
    shadow_mode: Optional[bool] = None,
    shadow_log_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes `order-select` CDS Hook.
    Screens draft MedicationRequest orders against neurological phenotype and
    chelator toxicity flags, returning `{"cards": []}` if no conflict exists.
    """
    if not isinstance(request_payload, dict) or "context" not in request_payload:
        raise ValueError("Invalid CDS Hooks payload: missing 'context'.")

    context = request_payload.get("context") or {}
    patient_id = context.get("patientId")
    cfg = load_clinical_thresholds()
    term = load_terminology_mappings()
    rxnorm_cfg = term["rxnorm_mappings"]

    bundle = _extract_bundle_from_cds_request(request_payload)
    patient_schema, _ = fhir_bundle_to_patient_schema(bundle, thresholds=cfg, terminology=term)

    # Inspect draftOrders for Wilson pharmacotherapy orders
    draft_orders = context.get("draftOrders") or {}
    draft_meds: List[str] = []
    if isinstance(draft_orders, dict):
        entries = draft_orders.get("entry", []) or []
        for ent in entries:
            res = ent.get("resource") if isinstance(ent, dict) else None
            if isinstance(res, dict) and res.get("resourceType") in ("MedicationRequest", "MedicationOrder"):
                reg = _match_rxnorm_or_term(res, rxnorm_cfg)
                if reg:
                    draft_meds.append(reg)

    if not draft_meds:
        return {"cards": []}

    # Overlay drafted regimen in initiation phase onto a working copy of patient_schema
    drafted_regimen = TreatmentRegimen(draft_meds[0])
    updated_tx = patient_schema.treatment_monitoring.model_copy(
        update={
            "regimen": drafted_regimen,
            "initiation_or_escalation_phase": ClinicalStatus.PRESENT,
        }
    )
    prospective_patient = patient_schema.model_copy(update={"treatment_monitoring": updated_tx})

    leipzig_res = evaluate_leipzig_score(prospective_patient, thresholds=cfg)
    safety_res = evaluate_clinical_safety(
        prospective_patient,
        leipzig_result=leipzig_res,
        ml_probability=None,
        thresholds=cfg,
    )

    cards: List[Dict[str, Any]] = []
    relevant_categories = {"NEUROLOGICAL", "TOXICITY"}
    order_alerts = [
        a for a in safety_res.alerts
        if a.category in relevant_categories and a.severity in (AlertSeverity.CRITICAL, AlertSeverity.WARNING)
    ]
    if order_alerts:
        highest_sev = AlertSeverity.CRITICAL if any(a.severity == AlertSeverity.CRITICAL for a in order_alerts) else AlertSeverity.WARNING
        top = order_alerts[0]
        detail_lines = [
            f"[{a.severity.value}] {a.title}: {a.message} Action: {a.recommended_action}"
            for a in order_alerts
        ]
        cards.append(
            _make_cds_card(
                summary=top.title,
                detail="\n".join(detail_lines),
                indicator="critical" if highest_sev == AlertSeverity.CRITICAL else "warning",
                patient_id=patient_id,
                smart_launch_base_url=smart_launch_base_url,
            )
        )

    is_shadow = _resolve_shadow_mode(shadow_mode)
    effective_log_path = shadow_log_path or os.environ.get("PILOT_SHADOW_LOG_PATH")
    if is_shadow or effective_log_path:
        record_shadow_cds_event(
            hook="order-select",
            patient_id=str(patient_id) if patient_id is not None else "unknown",
            shadow_mode=is_shadow,
            candidate_cards=cards,
            leipzig_result=leipzig_res,
            safety_result=safety_res,
            log_path=effective_log_path,
        )
    if is_shadow:
        return {"cards": []}
    return {"cards": cards}
