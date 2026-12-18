"""
tests/test_phase6_pilot.py

Comprehensive Unit & Endpoint Test Suite for Phase 6 Step 6.1 (US Hospital Pilot):
1. Specialist feedback capture, concordance calculation, alert-fatigue / usability Likert
   scoring, and threshold sign-off metadata generation.
2. Retrospective EHR study runner across an enriched synthetic cohort (FHIR R4 Bundles
   and tabular patient records), computing Cohen's Kappa and median diagnostic delay saved.
3. Silent-mode shadow deployment (`PILOT_SHADOW_MODE=true` logs shadow card telemetry while
   suppressing UI cards `[]`, whereas `PILOT_SHADOW_MODE=false` surfaces cards normally).
4. Workflow ROI KPI computation (`alert_firing_rate`, `safety_catches`, chart-review time
   saved) and RBAC-protected `/api/pilot/feedback` and `/api/pilot/kpis` endpoints.
"""

import os
import tempfile
import time
import unittest

from app import app
from database import create_user, init_db, verify_audit_log_integrity
from pilot import (
    SpecialistFeedbackRecord,
    SpecialistFeedbackStore,
    SpecialistSpecialty,
    build_threshold_signoff_metadata,
    compute_cohens_kappa,
    compute_pilot_workflow_kpis,
    load_shadow_cds_events,
    run_retrospective_study,
)


def _make_alf_patient_view_payload(patient_id: str = "pat-pilot-alf-1") -> dict:
    return {
        "hook": "patient-view",
        "hookInstance": f"inst-{patient_id}",
        "context": {"patientId": patient_id},
        "prefetch": {
            "observations": {
                "resourceType": "Bundle",
                "entry": [
                    {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "1975-2"}]}, "valueQuantity": {"value": 14.0, "code": "mg/dL"}}},
                    {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "6301-6"}]}, "valueQuantity": {"value": 2.3, "code": "ratio"}}},
                    {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "1920-8"}]}, "valueQuantity": {"value": 250.0, "code": "U/L"}}},
                    {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "6690-2"}]}, "valueQuantity": {"value": 12.0, "code": "10*9/L"}}},
                    {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "1751-7"}]}, "valueQuantity": {"value": 2.2, "code": "g/dL"}}},
                ],
            },
            "conditions": {
                "resourceType": "Bundle",
                "entry": [
                    {"resource": {"resourceType": "Condition", "code": {"coding": [{"code": "13920009", "display": "Hepatic encephalopathy"}]}}}
                ],
            },
        },
    }


def _make_healthy_patient_view_payload(patient_id: str = "pat-pilot-healthy-1") -> dict:
    return {
        "hook": "patient-view",
        "hookInstance": f"inst-{patient_id}",
        "context": {"patientId": patient_id},
        "prefetch": {
            "observations": {
                "resourceType": "Bundle",
                "entry": [
                    {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "2064-4"}]}, "valueQuantity": {"value": 28.0, "code": "mg/dL"}}},
                    {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "5633-3"}]}, "valueQuantity": {"value": 22.0, "code": "ug/24h"}}},
                    {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "1742-6"}]}, "valueQuantity": {"value": 24.0, "code": "U/L"}}},
                    {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "1920-8"}]}, "valueQuantity": {"value": 22.0, "code": "U/L"}}},
                ],
            }
        },
    }


def _make_dpen_dystonia_order_select_payload(patient_id: str = "pat-pilot-neuro-1") -> dict:
    return {
        "hook": "order-select",
        "hookInstance": f"inst-order-{patient_id}",
        "context": {
            "patientId": patient_id,
            "draftOrders": {
                "resourceType": "Bundle",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "status": "draft",
                            "intent": "order",
                            "medicationCodeableConcept": {
                                "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "7980", "display": "D-penicillamine"}]
                            },
                        }
                    }
                ],
            },
        },
        "prefetch": {
            "conditions": {
                "resourceType": "Bundle",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "Condition",
                            "code": {"coding": [{"system": "http://snomed.info/sct", "code": "15802004", "display": "Dystonia"}]},
                            "severity": {"coding": [{"system": "http://snomed.info/sct", "code": "24484000", "display": "Severe"}]},
                        }
                    }
                ],
            }
        },
    }


class TestPhase6USHospitalPilot(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test_phase6_pilot.db")
        init_db(self.db_path)
        self.shadow_log_path = os.path.join(self.temp_dir.name, "shadow_cds.jsonl")
        self.feedback_path = os.path.join(self.temp_dir.name, "specialist_feedback.jsonl")

        self.orig_db = app.config.get("DB_PATH")
        self.orig_testing = app.config.get("TESTING")
        self.orig_csrf = app.config.get("WTF_CSRF_ENABLED")
        self.orig_shadow_mode = app.config.get("PILOT_SHADOW_MODE")
        self.orig_shadow_log = app.config.get("PILOT_SHADOW_LOG_PATH")
        self.orig_feedback_path = app.config.get("PILOT_FEEDBACK_PATH")
        self.orig_env_shadow = os.environ.get("PILOT_SHADOW_MODE")
        self.orig_env_shadow_log = os.environ.get("PILOT_SHADOW_LOG_PATH")

        app.config["DB_PATH"] = self.db_path
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        app.config["PILOT_SHADOW_MODE"] = None
        app.config["PILOT_SHADOW_LOG_PATH"] = self.shadow_log_path
        app.config["PILOT_FEEDBACK_PATH"] = self.feedback_path
        self.client = app.test_client()

    def tearDown(self):
        app.config["DB_PATH"] = self.orig_db
        app.config["TESTING"] = self.orig_testing
        app.config["WTF_CSRF_ENABLED"] = self.orig_csrf
        app.config["PILOT_SHADOW_MODE"] = self.orig_shadow_mode
        app.config["PILOT_SHADOW_LOG_PATH"] = self.orig_shadow_log
        app.config["PILOT_FEEDBACK_PATH"] = self.orig_feedback_path

        if self.orig_env_shadow is None:
            os.environ.pop("PILOT_SHADOW_MODE", None)
        else:
            os.environ["PILOT_SHADOW_MODE"] = self.orig_env_shadow

        if self.orig_env_shadow_log is None:
            os.environ.pop("PILOT_SHADOW_LOG_PATH", None)
        else:
            os.environ["PILOT_SHADOW_LOG_PATH"] = self.orig_env_shadow_log

        self.temp_dir.cleanup()

    def test_specialist_feedback_capture_concordance_and_alert_fatigue(self):
        store = SpecialistFeedbackStore(storage_path=self.feedback_path)
        reviews = [
            SpecialistFeedbackRecord(
                case_id="WD-CASE-01",
                reviewer_id="rev-hep-01",
                reviewer_name="Dr. Elena Rostova",
                credentials="MD, FAASLD",
                institution="Michigan Medicine Wilson Center",
                specialty=SpecialistSpecialty.HEPATOLOGY,
                leipzig_concordant=True,
                safety_alerts_appropriate=True,
                clinical_action_would_change=True,
                alert_fatigue_likert=5,
                usability_likert=4,
                threshold_signoff_approved=True,
                comments="Accurate Korman ratio and New Wilson Index alert.",
            ),
            SpecialistFeedbackRecord(
                case_id="WD-CASE-02",
                reviewer_id="rev-neuro-01",
                reviewer_name="Dr. Marcus Vance",
                credentials="MD, PhD",
                institution="Yale Wilson Center",
                specialty=SpecialistSpecialty.NEUROLOGY,
                leipzig_concordant=True,
                safety_alerts_appropriate=True,
                clinical_action_would_change=True,
                alert_fatigue_likert=4,
                usability_likert=5,
                threshold_signoff_approved=True,
                comments="D-penicillamine paradoxical worsening alert prevented harm.",
            ),
            SpecialistFeedbackRecord(
                case_id="WD-CASE-03",
                reviewer_id="rev-peds-01",
                reviewer_name="Dr. Priya Nair",
                credentials="MD",
                institution="Boston Childrens GI",
                specialty=SpecialistSpecialty.PEDIATRIC_GI,
                leipzig_concordant=False,
                safety_alerts_appropriate=True,
                clinical_action_would_change=False,
                alert_fatigue_likert=3,
                usability_likert=4,
                threshold_signoff_approved=False,
                comments="Borderline urine copper in acute hepatitis noted cleanly.",
            ),
        ]
        for rec in reviews:
            store.record_feedback(rec)

        summary = store.compute_feedback_summary()
        self.assertEqual(summary["total_reviews"], 3)
        self.assertAlmostEqual(summary["leipzig_concordance_rate"], 2 / 3, places=3)
        self.assertAlmostEqual(summary["safety_appropriateness_rate"], 1.0, places=4)
        self.assertAlmostEqual(summary["mean_alert_fatigue_likert"], 4.0, places=3)
        self.assertAlmostEqual(summary["mean_usability_likert"], 13 / 3, places=3)
        self.assertEqual(summary["threshold_signoff_count"], 2)
        self.assertIn("HEPATOLOGY", summary["by_specialty"])
        self.assertIn("NEUROLOGY", summary["by_specialty"])

        signoff = build_threshold_signoff_metadata(
            clinician_name="Dr. Elena Rostova",
            credentials="MD, FAASLD",
            specialty=SpecialistSpecialty.HEPATOLOGY,
            institution="Michigan Medicine Wilson Center",
            sign_off_date="2026-12-16",
        )
        self.assertEqual(signoff["review_status"], "CLINICIAN_APPROVED")
        self.assertEqual(signoff["reviewed_by"]["specialty"], "HEPATOLOGY")
        self.assertEqual(signoff["reviewed_by"]["sign_off_date"], "2026-12-16")

    def test_retrospective_study_runner_kappa_and_diagnostic_delay(self):
        self.assertAlmostEqual(compute_cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0]), 1.0, places=4)

        cohort = [
            # Case 1: Classical hepatic/neurologic WD (FHIR Bundle) with 420 days diagnostic delay
            {
                "case_id": "RETRO-WD-001",
                "adjudicated_wd_label": 1,
                "first_index_abnormal_date": "2024-01-10",
                "clinical_diagnosis_date": "2025-03-05",
                "fhir_bundle": {
                    "resourceType": "Bundle",
                    "type": "collection",
                    "entry": [
                        {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "2064-4"}]}, "valueQuantity": {"value": 8.0, "code": "mg/dL"}}},
                        {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "5633-3"}]}, "valueQuantity": {"value": 165.0, "code": "ug/24h"}}},
                        {"resource": {"resourceType": "Condition", "code": {"coding": [{"code": "77099004", "display": "Kayser-Fleischer ring"}]}}},
                    ],
                },
            },
            # Case 2: Fulminant Wilsonian ALF (tabular) with 18 days delay, Korman dual positive
            {
                "case_id": "RETRO-WD-002",
                "adjudicated_wd_label": 1,
                "first_index_abnormal_date": "2025-01-01",
                "clinical_diagnosis_date": "2025-01-19",
                "patient_data": {
                    "Age": 19,
                    "Sex": "Female",
                    "Ceruloplasmin Level": 11.0,
                    "Copper in Urine": 310.0,
                    "Total Bilirubin": 14.0,
                    "Alkaline Phosphatase (ALP)": 32.0,
                    "AST": 240.0,
                    "ALT": 85.0,
                    "Albumin": 2.3,
                    "Prothrombin Time / INR": 2.3,
                    "Neurological Symptoms Score": 2.0,
                    "Coombs Negative Hemolytic Anemia": "PRESENT",
                    "Hepatic Encephalopathy": "PRESENT",
                },
            },
            # Case 3: Neurological WD with biallelic variants + KF rings (180 days delay)
            {
                "case_id": "RETRO-WD-003",
                "adjudicated_wd_label": 1,
                "first_index_abnormal_date": "2024-06-01",
                "clinical_diagnosis_date": "2024-11-28",
                "patient_data": {
                    "Age": 23,
                    "Sex": "Male",
                    "Ceruloplasmin Level": 7.5,
                    "Copper in Urine": 140.0,
                    "Kayser-Fleischer Rings": 1,
                    "Neurological Symptoms Score": 6.0,
                    "ATB7B Gene Mutation": 1,
                },
            },
            # Case 4: Non-Wilson mimic - MASLD with normal ceruloplasmin and urine Cu
            {
                "case_id": "RETRO-MIMIC-001",
                "adjudicated_wd_label": 0,
                "patient_data": {
                    "Age": 42,
                    "Sex": "Male",
                    "Ceruloplasmin Level": 28.0,
                    "Copper in Urine": 24.0,
                    "ALT": 78.0,
                    "AST": 52.0,
                    "Kayser-Fleischer Rings": 0,
                },
            },
            # Case 5: Non-Wilson mimic - Essential tremor with normal copper panel
            {
                "case_id": "RETRO-MIMIC-002",
                "adjudicated_wd_label": 0,
                "patient_data": {
                    "Age": 55,
                    "Sex": "Female",
                    "Ceruloplasmin Level": 31.0,
                    "Copper in Urine": 18.0,
                    "Neurological Symptoms Score": 4.0,
                    "Kayser-Fleischer Rings": 0,
                },
            },
            # Case 6: Non-Wilson mimic - Acetaminophen ALF (ALP/Bili > 4, AST/ALT < 2.2, normal Cu)
            {
                "case_id": "RETRO-MIMIC-003",
                "adjudicated_wd_label": 0,
                "patient_data": {
                    "Age": 29,
                    "Sex": "Female",
                    "Ceruloplasmin Level": 26.0,
                    "Copper in Urine": 30.0,
                    "Total Bilirubin": 6.0,
                    "Alkaline Phosphatase (ALP)": 95.0,
                    "AST": 2100.0,
                    "ALT": 2400.0,
                    "Prothrombin Time / INR": 2.1,
                    "Hepatic Encephalopathy": "PRESENT",
                },
            },
        ]

        report = run_retrospective_study(cohort, use_ml_ensemble=False)
        self.assertEqual(report["n_cases"], 6)
        self.assertEqual(report["cohens_kappa"], 1.0)
        self.assertEqual(report["percent_agreement"], 1.0)
        delay_stats = report["diagnostic_delay_stats"]
        self.assertEqual(delay_stats["n_wd_cases_with_dates"], 3)
        self.assertEqual(delay_stats["n_wd_cases_flagged_at_index"], 3)
        self.assertEqual(delay_stats["median_historical_delay_days"], 180.0)
        self.assertEqual(delay_stats["median_potential_days_saved"], 180.0)
        self.assertGreaterEqual(report["cases_with_safety_alerts"], 2)

    def test_shadow_mode_cds_suppression_logging_and_workflow_kpis(self):
        # 1. Shadow mode enabled via env var: UI cards suppressed ([]) while telemetry logs full catch
        os.environ["PILOT_SHADOW_MODE"] = "true"

        res_alf_shadow = self.client.post(
            "/cds-services/neuromed-patient-view",
            json=_make_alf_patient_view_payload("MRN-SHADOW-ALF-01"),
        )
        self.assertEqual(res_alf_shadow.status_code, 200)
        self.assertEqual(res_alf_shadow.get_json()["cards"], [])

        res_order_shadow = self.client.post(
            "/cds-services/neuromed-order-select",
            json=_make_dpen_dystonia_order_select_payload("MRN-SHADOW-NEURO-02"),
        )
        self.assertEqual(res_order_shadow.status_code, 200)
        self.assertEqual(res_order_shadow.get_json()["cards"], [])

        res_healthy_shadow = self.client.post(
            "/cds-services/neuromed-patient-view",
            json=_make_healthy_patient_view_payload("MRN-SHADOW-HEALTHY-03"),
        )
        self.assertEqual(res_healthy_shadow.status_code, 200)
        self.assertEqual(res_healthy_shadow.get_json()["cards"], [])

        events = load_shadow_cds_events(log_path=self.shadow_log_path)
        self.assertEqual(len(events), 3)
        self.assertTrue(all(e.shadow_mode for e in events))
        # Ensure raw patient IDs are never written to shadow telemetry (only HMAC blind index)
        with open(self.shadow_log_path, "r", encoding="utf-8") as fh:
            raw_log = fh.read()
        self.assertNotIn("MRN-SHADOW-ALF-01", raw_log)
        self.assertNotIn("MRN-SHADOW-NEURO-02", raw_log)

        self.assertEqual(events[0].would_have_fired_cards, 1)
        self.assertEqual(events[0].highest_indicator, "critical")
        self.assertIn("ALF_KORMAN", events[0].safety_catches)

        self.assertEqual(events[1].would_have_fired_cards, 1)
        self.assertIn("D_PENICILLAMINE_PARADOXICAL_WORSENING", events[1].safety_catches)

        self.assertEqual(events[2].would_have_fired_cards, 0)

        # Verify KPI math: 2 flagged * 12m + 1 unflagged * 2m = 26 minutes saved
        kpis = compute_pilot_workflow_kpis(events=events)
        self.assertEqual(kpis["total_hook_invocations"], 3)
        self.assertEqual(kpis["events_with_alerts"], 2)
        self.assertAlmostEqual(kpis["alert_firing_rate"], 2 / 3, places=3)
        self.assertEqual(kpis["safety_catches"]["ALF_KORMAN"], 1)
        self.assertEqual(kpis["safety_catches"]["D_PENICILLAMINE_PARADOXICAL_WORSENING"], 1)
        self.assertEqual(kpis["estimated_chart_review_minutes_saved"], 26.0)
        self.assertEqual(kpis["workup_completeness_lift_eligible"], 2)

        # 2. Shadow mode disabled: cards surface normally to the EHR UI
        os.environ["PILOT_SHADOW_MODE"] = "false"
        res_live = self.client.post(
            "/cds-services/neuromed-patient-view",
            json=_make_alf_patient_view_payload("MRN-LIVE-ALF-04"),
        )
        self.assertEqual(res_live.status_code, 200)
        cards_live = res_live.get_json()["cards"]
        self.assertEqual(len(cards_live), 1)
        self.assertEqual(cards_live[0]["indicator"], "critical")

    def test_pilot_feedback_and_kpi_api_rbac_and_audit(self):
        # Unauthenticated calls must be rejected (401/302)
        unauth_kpis = self.client.get("/api/pilot/kpis")
        self.assertIn(unauth_kpis.status_code, (302, 401))

        lab_user = create_user(
            "pilot_lab_user",
            "LabPass123!",
            "Lab Tech",
            "lab_staff",
            db_path=self.db_path,
        )
        clinician_user = create_user(
            "dr_rostova",
            "ClinicianPass123!",
            "Dr. Elena Rostova",
            "clinician",
            db_path=self.db_path,
        )

        # Lab staff role does not have permission for /api/pilot/feedback (admin/clinician only)
        with self.client.session_transaction() as sess:
            sess["user_id"] = lab_user["user_id"]
            sess["username"] = lab_user["username"]
            sess["role"] = lab_user["role"]
            sess["full_name"] = lab_user["full_name"]
            sess["last_active"] = time.time()

        denied_resp = self.client.post(
            "/api/pilot/feedback",
            json={
                "case_id": "CASE-X",
                "reviewer_id": "lab_user",
                "reviewer_name": "Lab User",
                "specialty": "LABORATORY_MEDICINE",
                "leipzig_concordant": True,
                "safety_alerts_appropriate": True,
                "alert_fatigue_likert": 5,
                "usability_likert": 5,
            },
        )
        self.assertEqual(denied_resp.status_code, 403)

        # Clinician role succeeds on both POST /api/pilot/feedback and GET /api/pilot/kpis
        os.environ["PILOT_SHADOW_MODE"] = "true"
        self.client.post(
            "/cds-services/neuromed-patient-view",
            json=_make_alf_patient_view_payload("MRN-API-ALF-01"),
        )

        with self.client.session_transaction() as sess:
            sess["user_id"] = clinician_user["user_id"]
            sess["username"] = clinician_user["username"]
            sess["role"] = clinician_user["role"]
            sess["full_name"] = clinician_user["full_name"]
            sess["last_active"] = time.time()

        fb_resp = self.client.post(
            "/api/pilot/feedback",
            json={
                "case_id": "MRN-API-ALF-01",
                "reviewer_id": "rev-10",
                "reviewer_name": "Dr. Elena Rostova",
                "specialty": "HEPATOLOGY",
                "leipzig_concordant": True,
                "safety_alerts_appropriate": True,
                "clinical_action_would_change": True,
                "alert_fatigue_likert": 5,
                "usability_likert": 5,
                "threshold_signoff_approved": True,
            },
        )
        self.assertEqual(fb_resp.status_code, 201)
        fb_json = fb_resp.get_json()
        self.assertTrue(fb_json["success"])
        self.assertEqual(fb_json["summary"]["total_reviews"], 1)
        self.assertEqual(fb_json["summary"]["leipzig_concordance_rate"], 1.0)

        kpi_resp = self.client.get("/api/pilot/kpis")
        self.assertEqual(kpi_resp.status_code, 200)
        kpi_json = kpi_resp.get_json()
        self.assertTrue(kpi_json["success"])
        self.assertTrue(kpi_json["pilot_shadow_mode"])
        self.assertEqual(kpi_json["shadow_workflow_kpis"]["total_hook_invocations"], 1)
        self.assertEqual(kpi_json["specialist_feedback_summary"]["total_reviews"], 1)

        # Tamper-evident audit ledger stays valid after recording pilot feedback
        chain_check = verify_audit_log_integrity(self.db_path)
        self.assertTrue(chain_check["valid"], chain_check)


if __name__ == "__main__":
    unittest.main()
