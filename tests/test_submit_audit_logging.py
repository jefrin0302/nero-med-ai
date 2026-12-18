"""
tests/test_submit_audit_logging.py

Automated tests for Enhancement B (Clinical Recommendation Audit Logging on /submit):
1. /submit persists exactly 1 rag_query_logs row per execution across all 5 statuses:
   VERIFIED_GROUNDED, PARTIAL_GROUNDED, UNGROUNDED, CONTRADICTED, ABSTAINED.
2. Zero PHI (patientName, patientId, raw lab values) leaks into rag_query_logs.
3. Missing/malformed telemetry and empty recommendation text are handled safely.
4. Simulated log_rag_query() exception never crashes /submit or alters safety-gated advice.
5. Lower-level RAG functions do not write duplicate rag_query_logs rows.
"""

import gc
import json
import os
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app import app, rag_assistant
from database import create_user, get_recent_rag_queries, init_db
from rag_system import (
    VALIDATION_STATUS_ABSTAINED,
    VALIDATION_STATUS_CONTRADICTED,
    VALIDATION_STATUS_PARTIAL,
    VALIDATION_STATUS_UNGROUNDED,
    VALIDATION_STATUS_VERIFIED,
)


def _synthetic_submit_form(patient_name="Alice SensitiveName", patient_id="NEUROMED987"):
    return {
        "patientName": patient_name,
        "patientId": patient_id,
        "inputAge": "29",
        "inputGender": "Female",
        "inputRegion": "South",
        "inputSocioeconomicStatus": "Medium",
        "inputBMI": "22.1",
        "inputAlcoholUse": "False",
        "inputCeruloplasmin": "9.2",
        "inputCopperBlood": "65.0",
        "inputFreeCopperBlood": "24.5",
        "inputCopperUrine": "152.0",
        "inputALT": "94.0",
        "inputAST": "88.0",
        "inputTotalBilirubin": "2.1",
        "inputAlbumin": "3.4",
        "inputALP": "120.0",
        "inputProthrombin": "1.25",
        "inputGGT": "62.0",
        "inputKFR": "Yes",
        "inputNeurological": "2.0",
        "inputPsychiatric": "No",
        "inputCognitive": "85.0",
        "inputFamilyHistory": "Yes",
        "inputGeneMutation": "Yes",
    }


class TestSubmitAuditLogging(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test_submit_audit.db")
        init_db(self.db_path)

        self.orig_db = app.config.get("DB_PATH")
        self.orig_testing = app.config.get("TESTING")
        self.orig_csrf = app.config.get("WTF_CSRF_ENABLED")
        self.orig_gem = rag_assistant.gemini_client
        self.orig_llm = rag_assistant.llm

        app.config["DB_PATH"] = self.db_path
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        rag_assistant.gemini_client = None
        rag_assistant.llm = None

        self.clinician = create_user(
            "audit_doc", "ClinicianPass123!", "Dr. Audit", "clinician", db_path=self.db_path
        )
        self.client = app.test_client()
        with self.client.session_transaction() as sess:
            sess["user_id"] = self.clinician["user_id"]
            sess["username"] = self.clinician["username"]
            sess["role"] = self.clinician["role"]
            sess["full_name"] = self.clinician["full_name"]
            sess["last_active"] = time.time()

    def tearDown(self):
        rag_assistant.gemini_client = self.orig_gem
        rag_assistant.llm = self.orig_llm
        app.config["DB_PATH"] = self.orig_db
        app.config["TESTING"] = self.orig_testing
        app.config["WTF_CSRF_ENABLED"] = self.orig_csrf
        gc.collect()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_submit_persists_single_row_across_all_five_statuses_without_phi(self):
        statuses = [
            (VALIDATION_STATUS_VERIFIED, "gemini", 1, None, 1.0, []),
            (VALIDATION_STATUS_PARTIAL, "gemini", 1, "partial_grounding_sanitized", 0.5, []),
            (VALIDATION_STATUS_UNGROUNDED, "extractive", 0, "ungrounded_llm_response", 0.0, []),
            (VALIDATION_STATUS_CONTRADICTED, "safety_gate", 0, "contraindication_blocked", 0.0, ["Contradicts lifelong therapy."]),
            (VALIDATION_STATUS_ABSTAINED, "abstention", 1, "empty_retrieval", 1.0, []),
        ]

        for idx, (st, eng, cit_val, fb, ratio, flags) in enumerate(statuses):
            with self.subTest(status=st):
                p_name = f"SecretPatient{idx}"
                p_id = f"NEUROMED90{idx}"
                tel = {
                    "latency_ms": 12.3,
                    "synthesis_engine": eng,
                    "citation_valid": cit_val,
                    "fallback_reason": fb,
                    "retrieved_passages_count": 3,
                    "sources_cited": [{"source": "AASLD WD Guidelines.pdf", "page": 7}],
                    "original_query": f"Patient {p_name} Ceruloplasmin: 9.2 Urinary Copper: 152.0",
                    "validation_status": st,
                    "grounded_claim_ratio": ratio,
                    "contraindication_flags": flags,
                    "grounding_report": {
                        "validation_status": st,
                        "is_grounded": st in (VALIDATION_STATUS_VERIFIED, VALIDATION_STATUS_ABSTAINED),
                        "grounded_claim_ratio": ratio,
                        "citation_coverage_ratio": 1.0,
                        "mean_canonical_overlap": 0.8,
                        "numerical_grounding_passed": True,
                        "contraindication_passed": st != VALIDATION_STATUS_CONTRADICTED,
                        "total_claims": 1,
                        "supported_claims_count": 1 if st == VALIDATION_STATUS_VERIFIED else 0,
                        "partial_claims_count": 1 if st == VALIDATION_STATUS_PARTIAL else 0,
                        "unsupported_claims_count": 1 if st == VALIDATION_STATUS_UNGROUNDED else 0,
                        "contradicted_claims_count": 1 if st == VALIDATION_STATUS_CONTRADICTED else 0,
                        "uncited_claims_count": 0,
                        "contraindication_flags": flags,
                        "summary_reason": f"Summary for {p_name} ({p_id})",
                    },
                }
                advice = f"Guidance for {p_name} ({p_id}) [AASLD WD Guidelines.pdf, p. 7]."

                with patch.object(
                    rag_assistant,
                    "get_clinical_recommendations_with_telemetry",
                    return_value=(advice, tel),
                ):
                    resp = self.client.post("/submit", data=_synthetic_submit_form(p_name, p_id))
                self.assertEqual(resp.status_code, 200)

                rows = get_recent_rag_queries(limit=20, db_path=self.db_path)
                self.assertEqual(len(rows), idx + 1)
                latest = rows[0]
                self.assertEqual(latest["validation_status"], st)
                self.assertEqual(latest["query_text"], "Clinical recommendation request (/submit)")
                self.assertEqual(latest["username"], "audit_doc")

                details = json.loads(latest["validation_details_json"])
                self.assertEqual(details["workflow"], "clinical_recommendation")
                self.assertEqual(details["validation_status"], st)
                self.assertEqual(details["grounded_claim_ratio"], ratio)
                self.assertEqual(details["contraindication_flags"], flags)

                # Strict PHI exclusion across all persisted fields
                combined_persisted = (
                    latest["query_text"]
                    + " "
                    + (latest["response_text"] or "")
                    + " "
                    + (latest["validation_details_json"] or "")
                )
                self.assertNotIn(p_name, combined_persisted)
                self.assertNotIn(p_id, combined_persisted)
                self.assertNotIn("152.0", combined_persisted)
                self.assertNotIn("9.2", combined_persisted)

    def test_submit_handles_missing_telemetry_and_empty_recommendation(self):
        with patch.object(
            rag_assistant,
            "get_clinical_recommendations_with_telemetry",
            return_value=("", None),
        ):
            resp = self.client.post("/submit", data=_synthetic_submit_form("Blank Rec", "NEUROMED777"))
        self.assertEqual(resp.status_code, 200)

        rows = get_recent_rag_queries(limit=5, db_path=self.db_path)
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]["validation_status"])
        details = json.loads(rows[0]["validation_details_json"])
        self.assertEqual(details["workflow"], "clinical_recommendation")

    def test_log_rag_query_failure_does_not_crash_submit_or_bypass_gate(self):
        safe_abst = (
            "The available clinical practice guidelines do not contain sufficient evidence "
            "to support the requested clinical statement safely."
        )
        blocked_tel = {
            "synthesis_engine": "safety_gate",
            "citation_valid": 0,
            "fallback_reason": "contraindication_blocked",
            "validation_status": VALIDATION_STATUS_CONTRADICTED,
            "grounded_claim_ratio": 0.0,
            "contraindication_flags": ["Contradicts lifelong therapy invariant."],
            "sources_cited": [],
            "grounding_report": {"validation_status": VALIDATION_STATUS_CONTRADICTED, "total_claims": 1},
        }
        with patch.object(
            rag_assistant,
            "get_clinical_recommendations_with_telemetry",
            return_value=(safe_abst, blocked_tel),
        ), patch("app.log_rag_query", side_effect=RuntimeError("SQLite write lock")):
            resp = self.client.post("/submit", data=_synthetic_submit_form())

        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("Safety Guardrail Blocked", html)
        self.assertIn("do not contain sufficient evidence", html.lower())

    def test_offline_end_to_end_submit_writes_single_audit_row(self):
        resp = self.client.post("/submit", data=_synthetic_submit_form("EndToEnd Patient", "NEUROMED555"))
        self.assertEqual(resp.status_code, 200)

        rows = get_recent_rag_queries(limit=10, db_path=self.db_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["validation_status"], VALIDATION_STATUS_VERIFIED)
        details = json.loads(rows[0]["validation_details_json"])
        self.assertEqual(details["workflow"], "clinical_recommendation")
        self.assertNotIn("EndToEnd Patient", json.dumps(rows[0]))
        self.assertNotIn("NEUROMED555", json.dumps(rows[0]))


if __name__ == "__main__":
    unittest.main()
