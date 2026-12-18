"""
tests/test_phase3_validation.py

Automated Test Suite for Phase 3 Step 3.1 (AI Validation & Live Pipeline Safety Wiring):
1. Exact 23-feature mapping parity between `PatientClinicalSchema.to_ml_feature_dict()`
   and `wilson_artifacts/preprocessor.joblib`.
2. Calibration and discrimination metric math (Brier Score, 10-bin ECE, AUROC, AUPRC,
   Sensitivity, Specificity, PPV, NPV).
3. Subgroup stratification across Age brackets, Clinical Phenotypes, Biological Sex,
   and Data Completeness.
4. Differential vignette benchmark validation (N >= 16) and safety trigger recall.
5. Live Flask `/submit` integration test verifying `evaluate_clinical_safety` enforces
   Phase 2 safety overrides in `result.html`.
"""

import os
import tempfile
import time
import unittest

import joblib
import numpy as np
import pandas as pd

from app import app
from clinical_schema import PatientClinicalSchema
from database import create_user, init_db
from validation.external_validation import (
    CANONICAL_ML_COLUMNS,
    compute_classification_and_calibration_metrics,
    compute_ece,
    run_vignette_validation,
)


class TestPhase3ValidationAndSafetyWiring(unittest.TestCase):
    def test_feature_parity_with_frozen_preprocessor(self):
        pre = joblib.load(os.path.join(os.path.dirname(os.path.dirname(__file__)), "wilson_artifacts", "preprocessor.joblib"))
        self.assertEqual(list(pre.feature_names_in_), CANONICAL_ML_COLUMNS)

        patient = PatientClinicalSchema.from_legacy_dict(
            {
                "Age": 25.0,
                "Sex": "Female",
                "Ceruloplasmin Level": None,
                "Copper in Urine": 110.0,
                "ATB7B Gene Mutation": None,
            }
        )
        ml_dict = patient.to_ml_feature_dict()
        self.assertEqual(list(ml_dict.keys()), CANONICAL_ML_COLUMNS)
        self.assertIsNone(ml_dict["Ceruloplasmin Level"])
        self.assertIsNone(ml_dict["ATB7B Gene Mutation"])

        X_proc = pre.transform(pd.DataFrame([ml_dict], columns=CANONICAL_ML_COLUMNS))
        self.assertEqual(X_proc.shape, (1, 30))
        self.assertFalse(np.isnan(X_proc).any())

    def test_calibration_and_classification_metric_math(self):
        # Known exact vectors: y=[1, 0, 1, 0], p=[0.8, 0.2, 0.9, 0.1]
        # Brier = mean([0.04, 0.04, 0.01, 0.01]) = 0.025
        # Bins: [0.1, 0.2] -> avg_conf=0.15, acc=0.0 -> 0.5*0.15 = 0.075
        #       [0.8, 0.9] -> avg_conf=0.85, acc=1.0 -> 0.5*0.15 = 0.075; total ECE = 0.15
        y_true = [1, 0, 1, 0]
        y_prob = [0.8, 0.2, 0.9, 0.1]
        ece = compute_ece(y_true, y_prob, n_bins=10)
        self.assertAlmostEqual(ece, 0.15, places=6)

        metrics = compute_classification_and_calibration_metrics(y_true, y_prob, threshold=0.50, n_bins=10)
        self.assertAlmostEqual(metrics["brier_score"], 0.025, places=6)
        self.assertAlmostEqual(metrics["ece_10_bins"], 0.15, places=6)
        self.assertEqual(metrics["auroc"], 1.0)
        self.assertEqual(metrics["auprc"], 1.0)
        self.assertEqual(metrics["sensitivity"], 1.0)
        self.assertEqual(metrics["specificity"], 1.0)
        self.assertEqual(metrics["ppv"], 1.0)
        self.assertEqual(metrics["npv"], 1.0)

        # Single-class subgroup handles AUROC/AUPRC safely as None
        single_metrics = compute_classification_and_calibration_metrics([1, 1], [0.9, 0.8])
        self.assertIsNone(single_metrics["auroc"])
        self.assertIsNone(single_metrics["auprc"])

    def test_differential_vignettes_subgroups_and_safety_recall(self):
        summary = run_vignette_validation()
        self.assertGreaterEqual(summary["n_vignettes"], 16)
        self.assertEqual(summary["safety_trigger_recall"], 1.0)

        # All 4 subgroup axes and expected buckets present
        subgroups = summary["subgroups"]
        self.assertEqual(set(subgroups["age_bracket"].keys()), {"<18", "18-40", ">40"})
        self.assertEqual(
            set(subgroups["clinical_phenotype"].keys()),
            {"Hepatic-predominant", "Neurologic/Mixed", "Asymptomatic/Other"},
        )
        self.assertEqual(set(subgroups["biological_sex"].keys()), {"Female", "Male"})
        self.assertEqual(set(subgroups["data_completeness"].keys()), {"<50%", ">=50%"})

        # Verify specific safety behavior on key differential cases
        by_id = {r["vignette_id"]: r for r in summary["per_case_results"]}
        self.assertEqual(by_id["US-WD-03"]["effective_risk_tier"], "CRITICAL_EMERGENCY_OVERRIDE")
        self.assertIn("ALF_COAGULOPATHY_ENCEPHALOPATHY", by_id["US-WD-03"]["fired_alert_ids"])
        self.assertIn("NEW_WILSON_INDEX_CRITICAL", by_id["US-WD-03"]["fired_alert_ids"])
        self.assertIn("KORMAN_DUAL_POSITIVE", by_id["US-WD-03"]["fired_alert_ids"])
        self.assertIn("PARADOXICAL_NEURO_WORSENING_CRITICAL", by_id["US-WD-02"]["fired_alert_ids"])
        self.assertEqual(by_id["US-CTRL-04"]["confirmed_leipzig_score"], 1)
        self.assertEqual(by_id["US-CTRL-04"]["effective_risk_tier"], "CRITICAL_EMERGENCY_OVERRIDE")
        self.assertIn("KORMAN_AST_ALT_HIGH", by_id["US-CTRL-08"]["fired_alert_ids"])

    def test_live_app_submit_enforces_phase2_safety_envelope(self):
        temp_dir = tempfile.TemporaryDirectory()
        try:
            db_path = os.path.join(temp_dir.name, "test_phase3_app.db")
            init_db(db_path)
            app.config["TESTING"] = True
            app.config["WTF_CSRF_ENABLED"] = False
            app.config["DB_PATH"] = db_path
            client = app.test_client()

            user = create_user("p3_clinician", "ClinicianPass123!", "Dr. Phase3", "clinician", db_path=db_path)
            with client.session_transaction() as sess:
                sess["user_id"] = user["user_id"]
                sess["username"] = user["username"]
                sess["role"] = user["role"]
                sess["full_name"] = user["full_name"]
                sess["last_active"] = time.time()

            # Submit non-Wilson ALF / low-risk-mimicking copper markers + INR 2.2 + hepatic encephalopathy
            form_data = {
                "patientName": "Phase3 Safety Wiring Patient",
                "patientId": "NEUROMED901",
                "inputAge": "46",
                "inputGender": "Male",
                "inputRegion": "North",
                "inputSocioeconomicStatus": "High",
                "inputBMI": "24.0",
                "inputAlcoholUse": "False",
                "inputCeruloplasmin": "28.0",
                "inputCopperBlood": "110.0",
                "inputFreeCopperBlood": "10.0",
                "inputCopperUrine": "25.0",
                "inputALT": "24.0",
                "inputAST": "25.0",
                "inputTotalBilirubin": "1.1",
                "inputAlbumin": "4.2",
                "inputALP": "90.0",
                "inputProthrombin": "2.2",
                "inputGGT": "30.0",
                "inputKFR": "No",
                "inputNeurological": "0.0",
                "inputPsychiatric": "No",
                "inputCognitive": "92.0",
                "inputFamilyHistory": "No",
                "inputGeneMutation": "No",
                "hepatic_encephalopathy": "PRESENT",
            }
            res = client.post("/submit", data=form_data)
            self.assertEqual(res.status_code, 200)
            html = res.get_data(as_text=True)
            self.assertIn("CRITICAL_EMERGENCY_OVERRIDE", html)
            self.assertIn("URGENT CLINICAL SAFETY OVERRIDE", html)
            self.assertIn("Acute Liver Failure (ALF) Criteria Met", html)
        finally:
            temp_dir.cleanup()


if __name__ == "__main__":
    unittest.main()
