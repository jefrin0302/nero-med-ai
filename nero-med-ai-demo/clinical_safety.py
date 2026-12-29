"""
clinical_safety.py

Phase 2 (Clinical Safety) — Acute Liver Failure (ALF), Korman Screening Ratios,
New Wilson Index (Dhawan), UWDRS Neurological Phenotyping & Paradoxical Worsening,
Treatment Monitoring (NCC & Urinary Copper Targets), Drug Toxicity Surveillance,
Pre-Analytical Specimen Quality Flags, and Safe Response Envelope for NeuroMed AI.

Operates deterministically from `config/clinical_thresholds.yaml` without modifying
trained ML ensemble weights.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from clinical_schema import (
    ClinicalStatus,
    LeipzigEvaluationResult,
    NeuroSeverity,
    PatientClinicalSchema,
    TreatmentRegimen,
    evaluate_leipzig_score,
    load_clinical_thresholds,
)


class AlertSeverity(str, Enum):
    """Clinical safety alert severity tiers."""

    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    INFO = "INFO"


class SafetyAlert(BaseModel):
    """Structured clinical safety alert with actionable guidance and citation."""

    model_config = ConfigDict(extra="forbid")

    alert_id: str
    category: str
    severity: AlertSeverity
    title: str
    message: str
    recommended_action: str
    guideline_reference: str


class ALFAssessment(BaseModel):
    """Acute Liver Failure, Korman biochemical ratios, and New Wilson Index (Dhawan 0-20)."""

    model_config = ConfigDict(extra="forbid")

    alf_triggered: bool
    ali_coagulopathy_triggered: bool
    inr_value: Optional[float] = None
    hepatic_encephalopathy_status: ClinicalStatus
    korman_alp_tb_ratio: Optional[float] = None
    korman_alp_tb_positive: bool = False
    korman_ast_alt_ratio: Optional[float] = None
    korman_ast_alt_positive: bool = False
    korman_dual_positive: bool = False
    new_wilson_index_score: int = 0
    new_wilson_index_max_possible: int = 20
    new_wilson_index_assessed_params: List[str] = Field(default_factory=list)
    new_wilson_index_unassessed_params: List[str] = Field(default_factory=list)
    new_wilson_index_breakdown: Dict[str, int] = Field(default_factory=dict)
    urgent_transplant_indicated: bool = False


class NeurologicalSafetyAssessment(BaseModel):
    """Structured neurological phenotype summary and paradoxical worsening risk."""

    model_config = ConfigDict(extra="forbid")

    motor_subtypes_present: List[str] = Field(default_factory=list)
    psychiatric_subtypes_present: List[str] = Field(default_factory=list)
    brain_mri_findings_present: List[str] = Field(default_factory=list)
    severe_dystonia_or_dysphagia: bool = False
    paradoxical_worsening_triggered: bool = False
    paradoxical_worsening_alert_level: Optional[AlertSeverity] = None


class TreatmentMonitoringAssessment(BaseModel):
    """Treatment regimen monitoring: NCC, urinary copper targets, and toxicity flags."""

    model_config = ConfigDict(extra="forbid")

    regimen: TreatmentRegimen
    ncc_ug_dl: Optional[float] = None
    ncc_status: str = "UNASSESSED"
    urinary_copper_ug_24h: Optional[float] = None
    urinary_copper_target_status: str = "UNASSESSED"
    toxicity_flags: List[str] = Field(default_factory=list)


class SafeResponseEnvelope(BaseModel):
    """
    Safety guardrail wrapper that overrides low ML probabilities when high-acuity
    clinical triggers fire and enforces prohibited/required actions.
    """

    model_config = ConfigDict(extra="forbid")

    effective_risk_tier: str
    ml_probability_raw: Optional[float] = None
    confirmed_leipzig_score: Optional[int] = None
    override_applied: bool = False
    override_reason: Optional[str] = None
    mandatory_escalation_banner: Optional[str] = None
    prohibited_actions: List[str] = Field(default_factory=list)
    required_clinical_actions: List[str] = Field(default_factory=list)
    thresholds_metadata: Dict[str, Any] = Field(default_factory=dict)


class ClinicalSafetyResult(BaseModel):
    """Complete Phase 2 clinical safety evaluation output."""

    model_config = ConfigDict(extra="forbid")

    alerts: List[SafetyAlert] = Field(default_factory=list)
    alf_assessment: ALFAssessment
    neurological_safety: NeurologicalSafetyAssessment
    treatment_monitoring_assessment: TreatmentMonitoringAssessment
    specimen_quality_warnings: List[str] = Field(default_factory=list)
    safe_response_envelope: SafeResponseEnvelope


def _score_nwi_parameter(value: float, brackets: List[Dict[str, Any]]) -> int:
    for br in brackets:
        lo = float(br["min_inclusive"])
        hi = float(br["max_exclusive"]) if br["max_exclusive"] is not None else None
        if value >= lo and (hi is None or value < hi):
            return int(br["points"])
    return 0


def _extract_leipzig_score(
    patient: PatientClinicalSchema,
    leipzig_result: Optional[Union[Dict[str, Any], LeipzigEvaluationResult]],
    thresholds: Dict[str, Any],
) -> int:
    if leipzig_result is None:
        return evaluate_leipzig_score(patient, thresholds=thresholds).confirmed_leipzig_score
    if isinstance(leipzig_result, LeipzigEvaluationResult):
        return leipzig_result.confirmed_leipzig_score
    if "confirmed_leipzig_score" in leipzig_result and leipzig_result["confirmed_leipzig_score"] is not None:
        return int(leipzig_result["confirmed_leipzig_score"])
    if "total_score" in leipzig_result and leipzig_result["total_score"] is not None:
        return int(leipzig_result["total_score"])
    return evaluate_leipzig_score(patient, thresholds=thresholds).confirmed_leipzig_score


def evaluate_clinical_safety(
    patient: PatientClinicalSchema,
    leipzig_result: Optional[Union[Dict[str, Any], LeipzigEvaluationResult]] = None,
    ml_probability: Optional[float] = None,
    thresholds: Optional[Dict[str, Any]] = None,
) -> ClinicalSafetyResult:
    """
    Executes Phase 2 clinical safety evaluation across:
      1. Acute Liver Failure (ALF), Korman ratios, and New Wilson Index (Dhawan)
      2. UWDRS-aligned Neurological Phenotype & D-penicillamine paradoxical worsening
      3. Treatment monitoring (NCC, regimen-specific urinary copper, toxicity labs)
      4. Pre-analytical specimen-quality flags
      5. Safe response envelope (overriding low ML probability on high-acuity triggers)
    """
    cfg = thresholds or load_clinical_thresholds()
    safety_cfg = cfg["clinical_safety"]
    ml_cutoff = float(cfg["ml_risk_stratification"]["high_risk_probability_gte"])
    confirmed_leipzig = _extract_leipzig_score(patient, leipzig_result, cfg)

    alerts: List[SafetyAlert] = []
    specimen_warnings: List[str] = []

    # ------------------------------------------------------------------
    # 1. Pre-Analytical Specimen Quality Flags
    # ------------------------------------------------------------------
    sq = patient.specimen_quality
    sq_ref = safety_cfg["specimen_quality"]["guideline_reference"]
    sq_definitions = [
        (
            "hemolyzed_sample",
            sq.hemolyzed_sample,
            "Hemolyzed Specimen Flagged",
            "Sample hemolysis releases intracellular copper, AST, and LDH, falsely elevating total serum copper and AST/ALT ratios.",
            "Repeat serum copper and hepatic transaminase panel on a non-hemolyzed draw before diagnostic confirmation.",
        ),
        (
            "lipemic_sample",
            sq.lipemic_sample,
            "Lipemic Specimen Flagged",
            "Marked lipemia can interfere with nephelometric ceruloplasmin and spectrophotometric liver enzyme measurements.",
            "Request fasting redraw or ultracentrifuged plasma/serum clarification.",
        ),
        (
            "icteric_sample",
            sq.icteric_sample,
            "Icteric Specimen Flagged",
            "Severe hyperbilirubinemia (icterus) may interfere with colorimetric laboratory assays.",
            "Verify assay icteric index limits and confirm copper via atomic absorption / ICP-MS.",
        ),
        (
            "non_trace_element_free_tube",
            sq.non_trace_element_free_tube,
            "Non-Trace-Element-Free Collection Tube",
            "Standard blood/urine tubes leach exogenous trace metals, causing false-positive elevations in serum or urinary copper.",
            "Recollect specimen in a certified royal-blue trace-element-free tube / acid-washed 24h urine container.",
        ),
        (
            "incomplete_24h_urine_collection",
            sq.incomplete_24h_urine_collection,
            "Incomplete 24-Hour Urine Collection",
            "An incomplete or spot urine collection invalidates basal and therapeutic 24-hour urinary copper thresholds.",
            "Repeat full timed 24-hour urine collection with total volume and 24h urine creatinine verification.",
        ),
    ]
    for flag_id, finding, title, msg, action in sq_definitions:
        if finding.status == ClinicalStatus.PRESENT:
            specimen_warnings.append(f"{title}: {msg}")
            alerts.append(
                SafetyAlert(
                    alert_id=f"SPECIMEN_{flag_id.upper()}",
                    category="SPECIMEN_QUALITY",
                    severity=AlertSeverity.WARNING,
                    title=title,
                    message=msg,
                    recommended_action=action,
                    guideline_reference=sq_ref,
                )
            )

    # ------------------------------------------------------------------
    # 2. Acute Liver Failure (ALF), Korman Ratios, and New Wilson Index
    # ------------------------------------------------------------------
    alf_cfg = safety_cfg["alf_criteria"]
    korman_cfg = safety_cfg["korman_ratios"]
    nwi_cfg = safety_cfg["new_wilson_index"]

    inr_val = patient.prothrombin_time_inr.value if patient.prothrombin_time_inr.status != ClinicalStatus.UNASSESSED else None
    tb_val = patient.total_bilirubin.value if patient.total_bilirubin.status != ClinicalStatus.UNASSESSED else None
    alp_val = patient.alkaline_phosphatase_alp.value if patient.alkaline_phosphatase_alp.status != ClinicalStatus.UNASSESSED else None
    ast_val = patient.ast.value if patient.ast.status != ClinicalStatus.UNASSESSED else None
    alt_val = patient.alt.value if patient.alt.status != ClinicalStatus.UNASSESSED else None
    alb_val = patient.albumin.value if patient.albumin.status != ClinicalStatus.UNASSESSED else None
    wbc_val = patient.alf_context.wbc_count.value if patient.alf_context.wbc_count.status != ClinicalStatus.UNASSESSED else None
    enceph_status = patient.alf_context.hepatic_encephalopathy.status
    ali_status = patient.alf_context.acute_liver_injury.status

    coagulopathic = inr_val is not None and inr_val >= float(alf_cfg["coagulopathy_inr_gte"])
    alf_coag_enceph = coagulopathic and enceph_status == ClinicalStatus.PRESENT
    ali_coag_triggered = coagulopathic and (not alf_coag_enceph) and (
        ali_status == ClinicalStatus.PRESENT or (tb_val is not None and tb_val > float(cfg["reference_ranges"]["total_bilirubin"]["normal_max"]))
    )

    # Korman ratios
    korman_alp_tb_ratio: Optional[float] = None
    korman_alp_tb_positive = False
    if alp_val is not None and tb_val is not None and tb_val > 0.0:
        korman_alp_tb_ratio = round(alp_val / tb_val, 3)
        if tb_val > float(korman_cfg["min_total_bilirubin_for_alp_tb_gt"]) and korman_alp_tb_ratio < float(korman_cfg["alp_to_total_bilirubin_lt"]):
            korman_alp_tb_positive = True

    korman_ast_alt_ratio: Optional[float] = None
    korman_ast_alt_positive = False
    if ast_val is not None and alt_val is not None and alt_val > float(korman_cfg["min_alt_for_ast_alt_gt"]):
        korman_ast_alt_ratio = round(ast_val / alt_val, 3)
        if korman_ast_alt_ratio > float(korman_cfg["ast_to_alt_gt"]):
            korman_ast_alt_positive = True

    korman_dual_positive = korman_alp_tb_positive and korman_ast_alt_positive

    if korman_dual_positive:
        alerts.append(
            SafetyAlert(
                alert_id="KORMAN_DUAL_POSITIVE",
                category="KORMAN",
                severity=AlertSeverity.CRITICAL,
                title="Dual Korman Criteria Positive for Fulminant Wilsonian ALF",
                message=(
                    f"Both Korman ratios triggered: ALP/Total Bilirubin = {korman_alp_tb_ratio:.2f} (< 4.0) "
                    f"and AST/ALT = {korman_ast_alt_ratio:.2f} (> 2.2)."
                ),
                recommended_action="Initiate emergency Wilsonian ALF protocol, Coombs-negative hemolysis workup, and urgent liver transplant center notification.",
                guideline_reference=korman_cfg["guideline_reference"],
            )
        )
    else:
        if korman_alp_tb_positive:
            alerts.append(
                SafetyAlert(
                    alert_id="KORMAN_ALP_TB_LOW",
                    category="KORMAN",
                    severity=AlertSeverity.WARNING,
                    title="Korman Screening Ratio Triggered: Low ALP / Total Bilirubin",
                    message=f"ALP / Total Bilirubin ratio is {korman_alp_tb_ratio:.2f} (< {korman_cfg['alp_to_total_bilirubin_lt']}).",
                    recommended_action="Evaluate urgently for Wilson disease-associated acute liver injury and intravascular hemolysis.",
                    guideline_reference=korman_cfg["guideline_reference"],
                )
            )
        if korman_ast_alt_positive:
            hemolysis_note = " (Note: specimen hemolysis flagged, which can artificially raise AST.)" if sq.hemolyzed_sample.status == ClinicalStatus.PRESENT else ""
            alerts.append(
                SafetyAlert(
                    alert_id="KORMAN_AST_ALT_HIGH",
                    category="KORMAN",
                    severity=AlertSeverity.WARNING,
                    title="Korman Screening Ratio Triggered: Elevated AST / ALT",
                    message=f"AST / ALT ratio is {korman_ast_alt_ratio:.2f} (> {korman_cfg['ast_to_alt_gt']}).{hemolysis_note}",
                    recommended_action="Correlate with ALP/Total Bilirubin ratio, bilirubin, and hemolysis panel for Wilsonian hepatic presentation.",
                    guideline_reference=korman_cfg["guideline_reference"],
                )
            )

    # New Wilson Index (Dhawan 0-20)
    nwi_params_cfg = nwi_cfg["parameters"]
    nwi_inputs = {
        "total_bilirubin_mg_dl": tb_val,
        "inr": inr_val,
        "ast_u_l": ast_val,
        "wbc_10e9_l": wbc_val,
        "albumin_g_dl": alb_val,
    }
    nwi_score = 0
    nwi_max_possible = 0
    nwi_assessed: List[str] = []
    nwi_unassessed: List[str] = []
    nwi_breakdown: Dict[str, int] = {}

    for p_name, p_val in nwi_inputs.items():
        if p_val is not None:
            pts = _score_nwi_parameter(p_val, nwi_params_cfg[p_name]["brackets"])
            nwi_score += pts
            nwi_max_possible += pts
            nwi_assessed.append(p_name)
            nwi_breakdown[p_name] = pts
        else:
            nwi_max_possible += 4
            nwi_unassessed.append(p_name)

    urgent_nwi = nwi_score >= int(nwi_cfg["urgent_transplant_gte"])
    alf_triggered = alf_coag_enceph or urgent_nwi
    urgent_transplant_indicated = urgent_nwi or alf_coag_enceph

    if alf_coag_enceph:
        alerts.append(
            SafetyAlert(
                alert_id="ALF_COAGULOPATHY_ENCEPHALOPATHY",
                category="ALF",
                severity=AlertSeverity.CRITICAL,
                title="Acute Liver Failure (ALF) Criteria Met",
                message=f"Coagulopathy (INR {inr_val:.2f} >= {alf_cfg['coagulopathy_inr_gte']}) with hepatic encephalopathy PRESENT.",
                recommended_action="Immediate ICU/hepatology escalation and emergency liver transplantation evaluation; do not rely on outpatient oral chelation alone.",
                guideline_reference=alf_cfg["guideline_reference"],
            )
        )
    elif ali_coag_triggered:
        alerts.append(
            SafetyAlert(
                alert_id="ALI_COAGULOPATHY_WARNING",
                category="ALF",
                severity=AlertSeverity.WARNING,
                title="Acute Liver Injury with Coagulopathy (Pre-ALF Vigilance)",
                message=f"INR {inr_val:.2f} (>= {alf_cfg['coagulopathy_inr_gte']}) with acute hepatic injury/hyperbilirubinemia without overt encephalopathy.",
                recommended_action="Hospitalize/monitor serially for encephalopathy progression and compute full New Wilson Index.",
                guideline_reference=alf_cfg["guideline_reference"],
            )
        )

    if urgent_nwi:
        alerts.append(
            SafetyAlert(
                alert_id="NEW_WILSON_INDEX_CRITICAL",
                category="NEW_WILSON_INDEX",
                severity=AlertSeverity.CRITICAL,
                title=f"New Wilson Index (Dhawan) = {nwi_score}/20 (Urgent Transplant Threshold >= 11)",
                message=f"Confirmed NWI score is {nwi_score} (assessed parameters: {', '.join(nwi_assessed)}), strongly predicting mortality without liver transplantation.",
                recommended_action="Urgent liver transplantation listing / transfer to transplant center (consider plasmapheresis/MARS bridge).",
                guideline_reference=nwi_cfg["guideline_reference"],
            )
        )
    elif nwi_score >= int(nwi_cfg["breakpoint_monitor_gte"]):
        alerts.append(
            SafetyAlert(
                alert_id="NEW_WILSON_INDEX_BREAKPOINT",
                category="NEW_WILSON_INDEX",
                severity=AlertSeverity.WARNING,
                title=f"New Wilson Index (Dhawan) = {nwi_score}/20 (Breakpoint Zone 9–10)",
                message="NWI is near the 11-point transplant breakpoint; serial recalculation is required.",
                recommended_action="Repeat NWI parameters (Bilirubin, INR, AST, WBC, Albumin) every 12–24 hours with transplant team backup.",
                guideline_reference=nwi_cfg["guideline_reference"],
            )
        )

    alf_assessment = ALFAssessment(
        alf_triggered=alf_triggered,
        ali_coagulopathy_triggered=ali_coag_triggered,
        inr_value=inr_val,
        hepatic_encephalopathy_status=enceph_status,
        korman_alp_tb_ratio=korman_alp_tb_ratio,
        korman_alp_tb_positive=korman_alp_tb_positive,
        korman_ast_alt_ratio=korman_ast_alt_ratio,
        korman_ast_alt_positive=korman_ast_alt_positive,
        korman_dual_positive=korman_dual_positive,
        new_wilson_index_score=nwi_score,
        new_wilson_index_max_possible=nwi_max_possible,
        new_wilson_index_assessed_params=nwi_assessed,
        new_wilson_index_unassessed_params=nwi_unassessed,
        new_wilson_index_breakdown=nwi_breakdown,
        urgent_transplant_indicated=urgent_transplant_indicated,
    )

    # ------------------------------------------------------------------
    # 3. Structured Neurological Phenotype & Paradoxical Worsening Alerts
    # ------------------------------------------------------------------
    np_schema = patient.neurological_phenotype
    neuro_cfg = safety_cfg["neurological_safety"]
    motor_fields = ["tremor", "dystonia", "parkinsonism", "dysarthria_dysphagia", "ataxia", "chorea"]
    psych_fields = ["mood_disorder", "psychosis", "behavioral_personality_change", "cognitive_executive_decline"]
    mri_fields = ["basal_ganglia_t2_hyperintensity", "midbrain_giant_panda_sign", "thalamic_or_brainstem_lesions"]

    motor_present = [f for f in motor_fields if getattr(np_schema, f).status == ClinicalStatus.PRESENT]
    psych_present = [f for f in psych_fields if getattr(np_schema, f).status == ClinicalStatus.PRESENT]
    mri_present = [f for f in mri_fields if getattr(np_schema, f).status == ClinicalStatus.PRESENT]

    severe_dystonia_or_dysphagia = (
        (np_schema.dystonia.status == ClinicalStatus.PRESENT and np_schema.dystonia.severity == NeuroSeverity.SEVERE)
        or (np_schema.dysarthria_dysphagia.status == ClinicalStatus.PRESENT and np_schema.dysarthria_dysphagia.severity == NeuroSeverity.SEVERE)
        or np_schema.active_neurological_worsening.status == ClinicalStatus.PRESENT
    )

    regimen = patient.treatment_monitoring.regimen
    paradoxical_triggered = False
    paradoxical_level: Optional[AlertSeverity] = None

    if regimen.value in neuro_cfg["high_risk_worsening_agents"] and (motor_present or severe_dystonia_or_dysphagia):
        paradoxical_triggered = True
        if severe_dystonia_or_dysphagia:
            paradoxical_level = AlertSeverity.CRITICAL
            alerts.append(
                SafetyAlert(
                    alert_id="PARADOXICAL_NEURO_WORSENING_CRITICAL",
                    category="NEUROLOGICAL",
                    severity=AlertSeverity.CRITICAL,
                    title="High Risk of Paradoxical Neurological Worsening on D-Penicillamine",
                    message=(
                        f"Patient has severe bulbar/dystonic involvement ({', '.join(motor_present) or 'active decline'}) "
                        f"with regimen {regimen.value}. D-penicillamine can trigger irreversible paradoxical neurological deterioration."
                    ),
                    recommended_action="Avoid aggressive D-penicillamine dosing; obtain urgent neurology/hepatology review to consider trientine or zinc monotherapy or ultra-slow titration with serial UWDRS.",
                    guideline_reference=neuro_cfg["guideline_reference"],
                )
            )
        else:
            paradoxical_level = AlertSeverity.WARNING
            alerts.append(
                SafetyAlert(
                    alert_id="PARADOXICAL_NEURO_WORSENING_WARNING",
                    category="NEUROLOGICAL",
                    severity=AlertSeverity.WARNING,
                    title="Monitor for Paradoxical Neurological Worsening on Chelation",
                    message=f"Motor phenotype present ({', '.join(motor_present)}) with {regimen.value}.",
                    recommended_action="Use 'start low, go slow' titration and perform baseline + serial UWDRS neurological assessments.",
                    guideline_reference=neuro_cfg["guideline_reference"],
                )
            )
    elif (
        regimen.value in neuro_cfg["moderate_risk_worsening_agents"]
        and severe_dystonia_or_dysphagia
        and patient.treatment_monitoring.initiation_or_escalation_phase == ClinicalStatus.PRESENT
    ):
        paradoxical_triggered = True
        paradoxical_level = AlertSeverity.WARNING
        alerts.append(
            SafetyAlert(
                alert_id="PARADOXICAL_NEURO_WORSENING_TRIENTINE",
                category="NEUROLOGICAL",
                severity=AlertSeverity.WARNING,
                title="Monitor for Early Neurological Worsening During Trientine Initiation",
                message="Severe dystonia/dysphagia during chelator initiation/escalation carries paradoxical worsening risk.",
                recommended_action="Titrate gradually with close neurology follow-up and consider exchangeable copper monitoring.",
                guideline_reference=neuro_cfg["guideline_reference"],
            )
        )

    neuro_safety = NeurologicalSafetyAssessment(
        motor_subtypes_present=motor_present,
        psychiatric_subtypes_present=psych_present,
        brain_mri_findings_present=mri_present,
        severe_dystonia_or_dysphagia=severe_dystonia_or_dysphagia,
        paradoxical_worsening_triggered=paradoxical_triggered,
        paradoxical_worsening_alert_level=paradoxical_level,
    )

    # ------------------------------------------------------------------
    # 4. Treatment Monitoring Mode (NCC, Urinary Copper, Toxicity)
    # ------------------------------------------------------------------
    tx_cfg = safety_cfg["treatment_monitoring"]
    ncc_cfg = tx_cfg["ncc"]
    tox_cfg = tx_cfg["toxicity_thresholds"]
    tx = patient.treatment_monitoring

    serum_cu = patient.copper_blood_serum.value if patient.copper_blood_serum.status != ClinicalStatus.UNASSESSED else None
    cerulo = patient.ceruloplasmin_level.value if patient.ceruloplasmin_level.status != ClinicalStatus.UNASSESSED else None
    urine_cu = patient.copper_urine.value if patient.copper_urine.status != ClinicalStatus.UNASSESSED else None

    ncc_val: Optional[float] = None
    ncc_status = "UNASSESSED"
    is_active_therapy = regimen in (
        TreatmentRegimen.D_PENICILLAMINE,
        TreatmentRegimen.TRIENTINE,
        TreatmentRegimen.ZINC,
        TreatmentRegimen.DUAL_CHELATOR_ZINC,
    )

    if serum_cu is not None and cerulo is not None:
        factor = float(ncc_cfg["ceruloplasmin_copper_factor"])
        ncc_val = round(serum_cu - factor * cerulo, 2)
        if ncc_val < 0.0:
            ncc_status = "FORMULA_ARTIFACT_NEGATIVE"
            alerts.append(
                SafetyAlert(
                    alert_id="NCC_NEGATIVE_ARTIFACT",
                    category="TREATMENT_MONITORING",
                    severity=AlertSeverity.WARNING,
                    title="Negative Estimated NCC (Formula Artifact)",
                    message=f"Calculated NCC = {ncc_val:.2f} ug/dL (< 0), reflecting apoceruloplasmin or assay interference.",
                    recommended_action="Do not infer copper deficiency from negative NCC alone; obtain direct exchangeable copper (CuEXC / aNCC).",
                    guideline_reference=tx_cfg["guideline_reference"],
                )
            )
        elif ncc_val < float(ncc_cfg["over_depletion_lt"]):
            ncc_status = "OVER_DEPLETION_LOW"
            if is_active_therapy:
                alerts.append(
                    SafetyAlert(
                        alert_id="NCC_OVER_DEPLETION",
                        category="TREATMENT_MONITORING",
                        severity=AlertSeverity.WARNING,
                        title="Low NCC: Potential Copper Over-Depletion",
                        message=f"Estimated NCC = {ncc_val:.2f} ug/dL (< {ncc_cfg['over_depletion_lt']} ug/dL) on {regimen.value}.",
                        recommended_action="Evaluate for copper deficiency (CBC, ferritin/neutrophils) and consider dose reduction if 24h urinary copper is also suppressed.",
                        guideline_reference=tx_cfg["guideline_reference"],
                    )
                )
        elif ncc_val <= float(ncc_cfg["target_max"]):
            ncc_status = "ON_TARGET"
        elif ncc_val <= float(ncc_cfg["undertreatment_high_gt"]):
            ncc_status = "BORDERLINE_ELEVATED"
            if is_active_therapy:
                alerts.append(
                    SafetyAlert(
                        alert_id="NCC_BORDERLINE_ELEVATED",
                        category="TREATMENT_MONITORING",
                        severity=AlertSeverity.WARNING,
                        title="Borderline Elevated NCC on Therapy",
                        message=f"Estimated NCC = {ncc_val:.2f} ug/dL (> {ncc_cfg['target_max']} ug/dL) on {regimen.value}.",
                        recommended_action="Assess medication adherence, timing relative to meals, and 24h urinary copper excretion.",
                        guideline_reference=tx_cfg["guideline_reference"],
                    )
                )
        else:
            ncc_status = "UNDERTREATMENT_ELEVATED"
            if is_active_therapy:
                alerts.append(
                    SafetyAlert(
                        alert_id="NCC_UNDERTREATMENT_HIGH",
                        category="TREATMENT_MONITORING",
                        severity=AlertSeverity.WARNING,
                        title="Markedly Elevated NCC: Undertreatment or Non-Adherence Risk",
                        message=f"Estimated NCC = {ncc_val:.2f} ug/dL (> {ncc_cfg['undertreatment_high_gt']} ug/dL) while prescribed {regimen.value}.",
                        recommended_action="Verify adherence, dietary copper intake, and hepatic transaminases; evaluate need for regimen adjustment.",
                        guideline_reference=tx_cfg["guideline_reference"],
                    )
                )

    # Regimen-specific 24h urinary copper target check
    urine_target_status = "UNASSESSED"
    if regimen == TreatmentRegimen.UNTREATED:
        urine_target_status = "NOT_APPLICABLE_UNTREATED"
    elif is_active_therapy and urine_cu is not None:
        t_cfg = tx_cfg["urinary_copper_targets_ug_24h"][regimen.value]
        t_min = float(t_cfg["target_min"])
        t_max = float(t_cfg["target_max"])
        low_cut = float(t_cfg.get("low_output_lt", t_min))
        over_cut = float(t_cfg["over_depletion_lt"])
        under_cut = float(t_cfg["undertreatment_gt"])

        if urine_cu < low_cut:
            urine_target_status = "LOW_OVER_DEPLETION"
            alerts.append(
                SafetyAlert(
                    alert_id="TX_URINARY_COPPER_LOW",
                    category="TREATMENT_MONITORING",
                    severity=AlertSeverity.WARNING,
                    title=f"Low 24h Urinary Copper on {regimen.value}",
                    message=f"24h urinary copper = {urine_cu:.1f} ug/24h (below target {t_min:g}–{t_max:g} ug/24h; over-depletion cutoff < {over_cut:g}).",
                    recommended_action="Distinguish copper over-depletion (low NCC/ceruloplasmin/cytopenia) from medication non-adherence; check CBC and NCC.",
                    guideline_reference=tx_cfg["guideline_reference"],
                )
            )
        elif urine_cu > under_cut:
            urine_target_status = "ELEVATED_UNDERTREATMENT"
            alerts.append(
                SafetyAlert(
                    alert_id="TX_URINARY_COPPER_HIGH",
                    category="TREATMENT_MONITORING",
                    severity=AlertSeverity.WARNING,
                    title=f"Elevated 24h Urinary Copper Above Maintenance Target on {regimen.value}",
                    message=f"24h urinary copper = {urine_cu:.1f} ug/24h (above target {t_min:g}–{t_max:g} ug/24h).",
                    recommended_action="Evaluate medication adherence, meal-timing separation, dietary copper excess, or active hepatocellular injury.",
                    guideline_reference=tx_cfg["guideline_reference"],
                )
            )
        else:
            urine_target_status = "ON_TARGET"

    # Drug toxicity surveillance: cytopenias & proteinuria
    toxicity_flags: List[str] = []
    anc_val = tx.anc.value if tx.anc.status != ClinicalStatus.UNASSESSED else None
    plt_val = tx.platelets.value if tx.platelets.status != ClinicalStatus.UNASSESSED else None
    hb_val = tx.hemoglobin.value if tx.hemoglobin.status != ClinicalStatus.UNASSESSED else None
    uprot_val = tx.urine_protein_24h.value if tx.urine_protein_24h.status != ClinicalStatus.UNASSESSED else None

    if wbc_val is not None and wbc_val < float(tox_cfg["wbc_leukopenia_lt_10e9_l"]):
        sev = AlertSeverity.CRITICAL if wbc_val < float(tox_cfg["wbc_critical_lt_10e9_l"]) else AlertSeverity.WARNING
        toxicity_flags.append(f"leukopenia_wbc_{wbc_val:.2f}")
        alerts.append(
            SafetyAlert(
                alert_id="TOXICITY_LEUKOPENIA",
                category="TOXICITY",
                severity=sev,
                title="Leukopenia Detected During Monitoring",
                message=f"WBC = {wbc_val:.2f} x10^9/L (< {tox_cfg['wbc_leukopenia_lt_10e9_l']}).",
                recommended_action="Evaluate for chelator-induced marrow suppression or zinc/chelator-related copper deficiency; repeat CBC with differential.",
                guideline_reference=tx_cfg["guideline_reference"],
            )
        )

    if anc_val is not None and anc_val < float(tox_cfg["anc_neutropenia_lt_10e9_l"]):
        sev = AlertSeverity.CRITICAL if anc_val < float(tox_cfg["anc_critical_lt_10e9_l"]) else AlertSeverity.WARNING
        toxicity_flags.append(f"neutropenia_anc_{anc_val:.2f}")
        alerts.append(
            SafetyAlert(
                alert_id="TOXICITY_NEUTROPENIA",
                category="TOXICITY",
                severity=sev,
                title="Neutropenia Detected During Monitoring",
                message=f"ANC = {anc_val:.2f} x10^9/L (< {tox_cfg['anc_neutropenia_lt_10e9_l']}).",
                recommended_action="Hold suspect myelotoxic chelator or adjust dose urgently under specialist hematology/hepatology guidance.",
                guideline_reference=tx_cfg["guideline_reference"],
            )
        )

    if plt_val is not None and plt_val < float(tox_cfg["platelets_thrombocytopenia_lt_10e9_l"]):
        sev = AlertSeverity.CRITICAL if plt_val < float(tox_cfg["platelets_critical_lt_10e9_l"]) else AlertSeverity.WARNING
        toxicity_flags.append(f"thrombocytopenia_plt_{plt_val:.0f}")
        alerts.append(
            SafetyAlert(
                alert_id="TOXICITY_THROMBOCYTOPENIA",
                category="TOXICITY",
                severity=sev,
                title="Thrombocytopenia Detected During Monitoring",
                message=f"Platelets = {plt_val:.0f} x10^9/L (< {tox_cfg['platelets_thrombocytopenia_lt_10e9_l']}).",
                recommended_action="Differentiate drug-induced marrow toxicity (D-penicillamine/trientine) from cirrhosis-related hypersplenism.",
                guideline_reference=tx_cfg["guideline_reference"],
            )
        )

    if hb_val is not None and hb_val < float(tox_cfg["hemoglobin_anemia_lt_g_dl"]):
        toxicity_flags.append(f"anemia_hb_{hb_val:.1f}")
        cu_def_note = " Concurrent low NCC suggests possible copper-deficiency/sideroblastic anemia." if ncc_status == "OVER_DEPLETION_LOW" else ""
        alerts.append(
            SafetyAlert(
                alert_id="TOXICITY_ANEMIA",
                category="TOXICITY",
                severity=AlertSeverity.WARNING,
                title="Anemia Detected During Monitoring",
                message=f"Hemoglobin = {hb_val:.1f} g/dL (< {tox_cfg['hemoglobin_anemia_lt_g_dl']} g/dL).{cu_def_note}",
                recommended_action="Check reticulocytes, iron/ferritin, Coombs test, and copper status to distinguish hemolysis vs. copper-deficiency/drug toxicity.",
                guideline_reference=tx_cfg["guideline_reference"],
            )
        )

    if uprot_val is not None and uprot_val > float(tox_cfg["urine_protein_24h_warning_gt_g_24h"]):
        is_nephrotic = uprot_val > float(tox_cfg["urine_protein_24h_critical_gt_g_24h"])
        sev = AlertSeverity.CRITICAL if is_nephrotic else AlertSeverity.WARNING
        toxicity_flags.append(f"proteinuria_{uprot_val:.2f}g_24h")
        alerts.append(
            SafetyAlert(
                alert_id="TOXICITY_PROTEINURIA",
                category="TOXICITY",
                severity=sev,
                title="Proteinuria / Nephrotoxicity Alert",
                message=f"24h urine protein = {uprot_val:.2f} g/24h (> {tox_cfg['urine_protein_24h_warning_gt_g_24h']} g/24h).",
                recommended_action="Evaluate for D-penicillamine-induced membranous nephropathy / immune-complex glomerulonephritis; consider switching to trientine or zinc.",
                guideline_reference=tx_cfg["guideline_reference"],
            )
        )
    elif tx.proteinuria_dipstick_positive.status == ClinicalStatus.PRESENT:
        toxicity_flags.append("proteinuria_dipstick_positive")
        alerts.append(
            SafetyAlert(
                alert_id="TOXICITY_PROTEINURIA_DIPSTICK",
                category="TOXICITY",
                severity=AlertSeverity.WARNING,
                title="Positive Urine Protein Dipstick",
                message="Dipstick proteinuria flagged during therapy monitoring.",
                recommended_action="Quantify 24-hour urine protein excretion to screen for chelator nephrotoxicity.",
                guideline_reference=tx_cfg["guideline_reference"],
            )
        )

    tx_assessment = TreatmentMonitoringAssessment(
        regimen=regimen,
        ncc_ug_dl=ncc_val,
        ncc_status=ncc_status,
        urinary_copper_ug_24h=urine_cu,
        urinary_copper_target_status=urine_target_status,
        toxicity_flags=toxicity_flags,
    )

    # ------------------------------------------------------------------
    # 5. Safe Response Envelope (ML Low-Risk Override & Mandatory Guardrails)
    # ------------------------------------------------------------------
    ml_low = ml_probability is not None and ml_probability < ml_cutoff
    override_applied = False
    override_reason: Optional[str] = None
    mandatory_banner: Optional[str] = None
    prohibited_actions: List[str] = []
    required_actions: List[str] = []

    if alf_triggered or korman_dual_positive:
        effective_tier = "CRITICAL_EMERGENCY_OVERRIDE"
        if ml_low:
            override_applied = True
            override_reason = (
                f"Low ML probability ({ml_probability:.2f} < {ml_cutoff:.2f}) overridden by high-acuity "
                f"ALF/NWI/Korman safety trigger (NWI={nwi_score}, ALF={alf_coag_enceph}, KormanDual={korman_dual_positive})."
            )
        mandatory_banner = (
            "URGENT CLINICAL SAFETY OVERRIDE: Acute Liver Failure / high New Wilson Index criteria triggered. "
            "Immediate hepatology and liver transplantation evaluation required regardless of ML probability."
        )
        prohibited_actions.extend([
            "Do not discharge patient as routine low-risk outpatient.",
            "Do not rely on zinc monotherapy alone for acute liver failure.",
        ])
        required_actions.extend([
            "Immediate inpatient hepatology/ICU escalation and transplant center evaluation.",
            "Complete New Wilson Index (Bilirubin, INR, AST, WBC, Albumin) and Coombs-negative hemolysis panel.",
        ])
    elif ali_coag_triggered or korman_alp_tb_positive or korman_ast_alt_positive or confirmed_leipzig >= 4:
        effective_tier = "HIGH_CLINICAL_RISK"
        if ml_low:
            override_applied = True
            override_reason = (
                f"Low ML probability ({ml_probability:.2f} < {ml_cutoff:.2f}) overridden by clinical diagnostic/hepatic criteria "
                f"(Leipzig={confirmed_leipzig}, ALI_Coag={ali_coag_triggered}, Korman={korman_alp_tb_positive or korman_ast_alt_positive})."
            )
            mandatory_banner = (
                "CLINICAL SAFETY OVERRIDE: Diagnostic or acute hepatic warning criteria present despite low ML statistical score."
            )
        required_actions.append("Arrange urgent specialist hepatology/neurology diagnostic evaluation.")
    elif (ml_probability is not None and ml_probability >= ml_cutoff) or (2 <= confirmed_leipzig <= 3):
        effective_tier = "MODERATE_PROBABLE_WORKUP"
        required_actions.append("Complete unassessed Leipzig domains (slit-lamp exam, 24h urinary copper, brain MRI, ATP7B genetics).")
    else:
        effective_tier = "LOW_CLINICAL_RISK"
        prohibited_actions.append("No indication for empirical copper chelation therapy based solely on low-risk assessment.")

    if override_applied:
        alerts.append(
            SafetyAlert(
                alert_id="ML_LOW_RISK_SAFETY_OVERRIDE",
                category="RISK_OVERRIDE",
                severity=AlertSeverity.CRITICAL if effective_tier == "CRITICAL_EMERGENCY_OVERRIDE" else AlertSeverity.WARNING,
                title="ML Low-Risk Prediction Overridden by Clinical Safety Gate",
                message=override_reason or "High-acuity clinical criteria override low statistical probability.",
                recommended_action="Follow urgent clinical escalation actions; do not suppress clinical alerts based on ML score.",
                guideline_reference=safety_cfg["metadata"]["guideline_reference"],
            )
        )

    if paradoxical_triggered and paradoxical_level == AlertSeverity.CRITICAL:
        prohibited_actions.append("Avoid rapid or high-dose D-penicillamine initiation without specialist neurology co-management.")

    # Sort alerts: CRITICAL -> WARNING -> INFO
    severity_order = {AlertSeverity.CRITICAL: 0, AlertSeverity.WARNING: 1, AlertSeverity.INFO: 2}
    alerts.sort(key=lambda a: severity_order[a.severity])

    gov = cfg.get("governance", {})
    envelope = SafeResponseEnvelope(
        effective_risk_tier=effective_tier,
        ml_probability_raw=ml_probability,
        confirmed_leipzig_score=confirmed_leipzig,
        override_applied=override_applied,
        override_reason=override_reason,
        mandatory_escalation_banner=mandatory_banner,
        prohibited_actions=prohibited_actions,
        required_clinical_actions=required_actions,
        thresholds_metadata={
            "schema_version": cfg.get("schema_version"),
            "review_status": gov.get("review_status"),
            "reviewed_by": gov.get("reviewed_by"),
            "effective_date": gov.get("effective_date"),
        },
    )

    return ClinicalSafetyResult(
        alerts=alerts,
        alf_assessment=alf_assessment,
        neurological_safety=neuro_safety,
        treatment_monitoring_assessment=tx_assessment,
        specimen_quality_warnings=specimen_warnings,
        safe_response_envelope=envelope,
    )
