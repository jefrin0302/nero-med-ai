"""
tests/test_phase2_safety.py

Comprehensive Unit Test Suite for Phase 2 Step 2.1 (Clinical Safety):
1. Acute Liver Failure (ALF) override when ML probability is low (e.g., 0.15) with
   INR >= 1.5 + hepatic encephalopathy or New Wilson Index >= 11.
2. Korman biochemical screening ratios (ALP/Total Bilirubin < 4 and AST/ALT > 2.2).
3. Structured UWDRS-aligned neurological phenotype & D-penicillamine paradoxical worsening alerts.
4. Treatment monitoring mode: NCC calculation, undertreatment vs. copper deficiency,
   regimen-specific 24h urinary copper targets, and chelator cytopenia/proteinuria flags.
5. Pre-analytical specimen-quality warnings (hemolyzed, lipemic, icteric, non-trace tube, incomplete 24h urine).
"""

import unittest
from pydantic import ValidationError

from clinical_evaluation import calculate_patient_leipzig_breakdown
from clinical_safety import AlertSeverity, evaluate_clinical_safety
from clinical_schema import (
    ALFClinicalContextSchema,
    ClinicalStatus,
    NeuroSeverity,
    NeurologicalPhenotypeSchema,
    PatientClinicalSchema,
    SpecimenQualitySchema,
    TreatmentMonitoringSchema,
    TreatmentRegimen,
    TriStateFinding,
    TriStateNeuroSubtype,
    TriStateNumericVariable,
    TriStateUrinaryCopperVariable,
    evaluate_leipzig_score,
    load_clinical_thresholds,
)


class TestPhase2ClinicalSafety(unittest.TestCase):
    def setUp(self):
        self.cfg = load_clinical_thresholds()

    def test_alf_coagulopathy_encephalopathy_overrides_low_ml_probability(self):
        patient = PatientClinicalSchema(
            prothrombin_time_inr=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=1.85),
            total_bilirubin=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=6.2),
            alf_context=ALFClinicalContextSchema(
                hepatic_encephalopathy=TriStateFinding(status=ClinicalStatus.PRESENT),
            ),
        )
        leipzig_dict = evaluate_leipzig_score(patient, self.cfg).model_dump()
        res = evaluate_clinical_safety(patient, leipzig_result=leipzig_dict, ml_probability=0.15, thresholds=self.cfg)

        self.assertTrue(res.alf_assessment.alf_triggered)
        self.assertTrue(res.alf_assessment.urgent_transplant_indicated)
        self.assertTrue(res.safe_response_envelope.override_applied)
        self.assertEqual(res.safe_response_envelope.effective_risk_tier, "CRITICAL_EMERGENCY_OVERRIDE")
        self.assertEqual(res.safe_response_envelope.ml_probability_raw, 0.15)
        self.assertIsNotNone(res.safe_response_envelope.mandatory_escalation_banner)
        self.assertTrue(any(a.alert_id == "ALF_COAGULOPATHY_ENCEPHALOPATHY" and a.severity == AlertSeverity.CRITICAL for a in res.alerts))
        self.assertTrue(any(a.alert_id == "ML_LOW_RISK_SAFETY_OVERRIDE" for a in res.alerts))

    def test_new_wilson_index_gte_11_overrides_low_ml_probability(self):
        # Bilirubin 12.0 (+3), INR 2.1 (+3), AST 250 (+3), WBC 11.0 (+3), Albumin 2.2 (+3) => NWI = 15 >= 11
        patient = PatientClinicalSchema(
            total_bilirubin=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=12.0),
            prothrombin_time_inr=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=2.1),
            ast=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=250.0),
            albumin=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=2.2),
            alf_context=ALFClinicalContextSchema(
                wbc_count=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=11.0),
            ),
        )
        res = evaluate_clinical_safety(patient, leipzig_result={"confirmed_leipzig_score": 1}, ml_probability=0.15, thresholds=self.cfg)

        self.assertEqual(res.alf_assessment.new_wilson_index_score, 15)
        self.assertEqual(res.alf_assessment.new_wilson_index_max_possible, 15)
        self.assertTrue(res.alf_assessment.urgent_transplant_indicated)
        self.assertTrue(res.alf_assessment.alf_triggered)
        self.assertTrue(res.safe_response_envelope.override_applied)
        self.assertEqual(res.safe_response_envelope.effective_risk_tier, "CRITICAL_EMERGENCY_OVERRIDE")
        self.assertTrue(any(a.alert_id == "NEW_WILSON_INDEX_CRITICAL" and a.severity == AlertSeverity.CRITICAL for a in res.alerts))

    def test_new_wilson_index_maximum_20_and_breakpoint_zone(self):
        # Maximum 20/20
        p_max = PatientClinicalSchema(
            total_bilirubin=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=20.0),
            prothrombin_time_inr=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=2.8),
            ast=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=400.0),
            albumin=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=1.8),
            alf_context=ALFClinicalContextSchema(
                wbc_count=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=18.0),
            ),
        )
        r_max = evaluate_clinical_safety(p_max, leipzig_result={}, ml_probability=0.90, thresholds=self.cfg)
        self.assertEqual(r_max.alf_assessment.new_wilson_index_score, 20)

        # Breakpoint 9/20 -> WARNING
        # Bilirubin 9.0 (+2), INR 1.7 (+2), AST 160 (+2), WBC 8.5 (+2), Albumin 3.5 (+1) => 9
        p_bp = PatientClinicalSchema(
            total_bilirubin=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=9.0),
            prothrombin_time_inr=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=1.7),
            ast=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=160.0),
            albumin=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=3.5),
            alf_context=ALFClinicalContextSchema(
                wbc_count=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=8.5),
            ),
        )
        r_bp = evaluate_clinical_safety(p_bp, leipzig_result={}, ml_probability=0.40, thresholds=self.cfg)
        self.assertEqual(r_bp.alf_assessment.new_wilson_index_score, 9)
        self.assertFalse(r_bp.alf_assessment.urgent_transplant_indicated)
        self.assertTrue(any(a.alert_id == "NEW_WILSON_INDEX_BREAKPOINT" and a.severity == AlertSeverity.WARNING for a in r_bp.alerts))

    def test_korman_ratio_detection_single_and_dual(self):
        # Dual positive: ALP=36, TB=12 (ratio 3.0 < 4.0) & AST=160, ALT=60 (ratio 2.667 > 2.2)
        p_dual = PatientClinicalSchema(
            alkaline_phosphatase_alp=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=36.0),
            total_bilirubin=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=12.0),
            ast=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=160.0),
            alt=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=60.0),
        )
        r_dual = evaluate_clinical_safety(p_dual, leipzig_result={}, ml_probability=0.20, thresholds=self.cfg)
        self.assertEqual(r_dual.alf_assessment.korman_alp_tb_ratio, 3.0)
        self.assertTrue(r_dual.alf_assessment.korman_alp_tb_positive)
        self.assertGreater(r_dual.alf_assessment.korman_ast_alt_ratio, 2.2)
        self.assertTrue(r_dual.alf_assessment.korman_ast_alt_positive)
        self.assertTrue(r_dual.alf_assessment.korman_dual_positive)
        self.assertTrue(r_dual.safe_response_envelope.override_applied)
        self.assertTrue(any(a.alert_id == "KORMAN_DUAL_POSITIVE" and a.severity == AlertSeverity.CRITICAL for a in r_dual.alerts))

        # Normal bilirubin (1.0 mg/dL) with ALP=3.0 should NOT trigger ALP/TB ALF warning
        p_norm_tb = PatientClinicalSchema(
            alkaline_phosphatase_alp=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=3.0),
            total_bilirubin=TriStateNumericVariable(status=ClinicalStatus.ABSENT, value=1.0),
        )
        r_norm_tb = evaluate_clinical_safety(p_norm_tb, leipzig_result={}, ml_probability=0.10, thresholds=self.cfg)
        self.assertFalse(r_norm_tb.alf_assessment.korman_alp_tb_positive)

    def test_neurological_phenotype_and_d_penicillamine_paradoxical_worsening(self):
        # Severe dystonia + severe dysphagia on D-penicillamine -> CRITICAL paradoxical worsening alert
        p_sev = PatientClinicalSchema(
            neurological_phenotype=NeurologicalPhenotypeSchema(
                tremor=TriStateNeuroSubtype(status=ClinicalStatus.PRESENT, severity=NeuroSeverity.MODERATE),
                dystonia=TriStateNeuroSubtype(status=ClinicalStatus.PRESENT, severity=NeuroSeverity.SEVERE),
                dysarthria_dysphagia=TriStateNeuroSubtype(status=ClinicalStatus.PRESENT, severity=NeuroSeverity.SEVERE),
                mood_disorder=TriStateFinding(status=ClinicalStatus.PRESENT),
                basal_ganglia_t2_hyperintensity=TriStateFinding(status=ClinicalStatus.PRESENT),
                midbrain_giant_panda_sign=TriStateFinding(status=ClinicalStatus.PRESENT),
            ),
            treatment_monitoring=TreatmentMonitoringSchema(
                regimen=TreatmentRegimen.D_PENICILLAMINE,
                initiation_or_escalation_phase=ClinicalStatus.PRESENT,
            ),
        )
        r_sev = evaluate_clinical_safety(p_sev, leipzig_result={}, ml_probability=0.85, thresholds=self.cfg)
        self.assertIn("dystonia", r_sev.neurological_safety.motor_subtypes_present)
        self.assertIn("dysarthria_dysphagia", r_sev.neurological_safety.motor_subtypes_present)
        self.assertIn("mood_disorder", r_sev.neurological_safety.psychiatric_subtypes_present)
        self.assertIn("midbrain_giant_panda_sign", r_sev.neurological_safety.brain_mri_findings_present)
        self.assertTrue(r_sev.neurological_safety.severe_dystonia_or_dysphagia)
        self.assertTrue(r_sev.neurological_safety.paradoxical_worsening_triggered)
        self.assertEqual(r_sev.neurological_safety.paradoxical_worsening_alert_level, AlertSeverity.CRITICAL)
        self.assertTrue(any(a.alert_id == "PARADOXICAL_NEURO_WORSENING_CRITICAL" and a.severity == AlertSeverity.CRITICAL for a in r_sev.alerts))
        self.assertTrue(any("D-penicillamine" in act for act in r_sev.safe_response_envelope.prohibited_actions))

        # Contradictory severity on ABSENT/UNASSESSED subtype rejected
        with self.assertRaises(ValidationError):
            TriStateNeuroSubtype(status=ClinicalStatus.ABSENT, severity=NeuroSeverity.SEVERE)

    def test_treatment_monitoring_ncc_targets_overdepletion_and_toxicities(self):
        # 1. On-target D-penicillamine: Serum Cu = 45, Cp = 11 -> NCC = 45 - 3.15*11 = 10.35 (5-15 target), Urine Cu = 320 (200-500 target)
        p_ok = PatientClinicalSchema(
            copper_blood_serum=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=45.0),
            ceruloplasmin_level=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=11.0),
            copper_urine=TriStateUrinaryCopperVariable(status=ClinicalStatus.PRESENT, value=320.0),
            treatment_monitoring=TreatmentMonitoringSchema(regimen=TreatmentRegimen.D_PENICILLAMINE),
        )
        r_ok = evaluate_clinical_safety(p_ok, leipzig_result={}, ml_probability=None, thresholds=self.cfg)
        self.assertAlmostEqual(r_ok.treatment_monitoring_assessment.ncc_ug_dl, 10.35, places=2)
        self.assertEqual(r_ok.treatment_monitoring_assessment.ncc_status, "ON_TARGET")
        self.assertEqual(r_ok.treatment_monitoring_assessment.urinary_copper_target_status, "ON_TARGET")

        # 2. Undertreatment on Zinc: Serum Cu = 110, Cp = 20 -> NCC = 47.0 (> 25), Urine Cu = 110 (> 75)
        p_under = PatientClinicalSchema(
            copper_blood_serum=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=110.0),
            ceruloplasmin_level=TriStateNumericVariable(status=ClinicalStatus.ABSENT, value=20.0),
            copper_urine=TriStateUrinaryCopperVariable(status=ClinicalStatus.PRESENT, value=110.0),
            treatment_monitoring=TreatmentMonitoringSchema(regimen=TreatmentRegimen.ZINC),
        )
        r_under = evaluate_clinical_safety(p_under, leipzig_result={}, ml_probability=None, thresholds=self.cfg)
        self.assertAlmostEqual(r_under.treatment_monitoring_assessment.ncc_ug_dl, 47.0, places=2)
        self.assertEqual(r_under.treatment_monitoring_assessment.ncc_status, "UNDERTREATMENT_ELEVATED")
        self.assertEqual(r_under.treatment_monitoring_assessment.urinary_copper_target_status, "ELEVATED_UNDERTREATMENT")
        self.assertTrue(any(a.alert_id == "NCC_UNDERTREATMENT_HIGH" for a in r_under.alerts))
        self.assertTrue(any(a.alert_id == "TX_URINARY_COPPER_HIGH" for a in r_under.alerts))

        # 3. Over-depletion + cytopenia + nephrotic proteinuria on D-penicillamine:
        # Serum Cu = 35, Cp = 10 -> NCC = 3.5 (< 5.0), Urine Cu = 60 (< 200), ANC = 0.8 (CRITICAL), Plt = 45 (CRITICAL), Urine protein = 1.5 g/24h (CRITICAL)
        p_over = PatientClinicalSchema(
            copper_blood_serum=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=35.0),
            ceruloplasmin_level=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=10.0),
            copper_urine=TriStateUrinaryCopperVariable(status=ClinicalStatus.PRESENT, value=60.0),
            alf_context=ALFClinicalContextSchema(
                wbc_count=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=2.1),
            ),
            treatment_monitoring=TreatmentMonitoringSchema(
                regimen=TreatmentRegimen.D_PENICILLAMINE,
                anc=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=0.8),
                platelets=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=45.0),
                hemoglobin=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=8.9),
                urine_protein_24h=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=1.5),
            ),
        )
        r_over = evaluate_clinical_safety(p_over, leipzig_result={}, ml_probability=None, thresholds=self.cfg)
        self.assertEqual(r_over.treatment_monitoring_assessment.ncc_status, "OVER_DEPLETION_LOW")
        self.assertEqual(r_over.treatment_monitoring_assessment.urinary_copper_target_status, "LOW_OVER_DEPLETION")
        self.assertTrue(any("leukopenia" in f for f in r_over.treatment_monitoring_assessment.toxicity_flags))
        self.assertTrue(any("neutropenia" in f for f in r_over.treatment_monitoring_assessment.toxicity_flags))
        self.assertTrue(any("thrombocytopenia" in f for f in r_over.treatment_monitoring_assessment.toxicity_flags))
        self.assertTrue(any("anemia" in f for f in r_over.treatment_monitoring_assessment.toxicity_flags))
        self.assertTrue(any("proteinuria" in f for f in r_over.treatment_monitoring_assessment.toxicity_flags))
        self.assertTrue(any(a.alert_id == "TOXICITY_PROTEINURIA" and a.severity == AlertSeverity.CRITICAL for a in r_over.alerts))
        self.assertTrue(any(a.alert_id == "TOXICITY_NEUTROPENIA" and a.severity == AlertSeverity.CRITICAL for a in r_over.alerts))

    def test_specimen_quality_warnings_and_legacy_adapter_compatibility(self):
        patient = PatientClinicalSchema(
            specimen_quality=SpecimenQualitySchema(
                hemolyzed_sample=TriStateFinding(status=ClinicalStatus.PRESENT),
                incomplete_24h_urine_collection=TriStateFinding(status=ClinicalStatus.PRESENT),
                non_trace_element_free_tube=TriStateFinding(status=ClinicalStatus.PRESENT),
            )
        )
        res = evaluate_clinical_safety(patient, leipzig_result=calculate_patient_leipzig_breakdown({}), ml_probability=0.10, thresholds=self.cfg)
        self.assertEqual(len(res.specimen_quality_warnings), 3)
        self.assertTrue(any("Hemolyzed" in w for w in res.specimen_quality_warnings))
        self.assertTrue(any("Incomplete 24-Hour Urine" in w for w in res.specimen_quality_warnings))
        self.assertTrue(any("Non-Trace-Element-Free" in w for w in res.specimen_quality_warnings))
        self.assertEqual(len(patient.to_ml_feature_dict()), 23)


if __name__ == "__main__":
    unittest.main()
