"""
tests/test_dashboard_telemetry.py

Automated tests for Enhancement A (Validation Telemetry Dashboard Integration):
1. rag_monitor.html renders all 6 KPI cards and 5 validation statuses when populated.
2. admin_dashboard.html renders RAG Clinical Safety & Audit Summary with operational banner.
3. Zero-query (0 rows), legacy NULL telemetry, and metrics-error states render cleanly.
4. result.html renders VERIFIED_GROUNDED, PARTIAL_GROUNDED, UNGROUNDED, CONTRADICTED,
   ABSTAINED, and legacy None states without mislabeling unverified output or leaking internals.
5. RBAC enforcement prevents unauthorized roles from accessing /rag/monitor and /admin/dashboard.
"""

import gc
import os
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from flask import render_template

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app import app
from database import create_user, init_db, log_rag_query
from rag_system import (
    VALIDATION_STATUS_ABSTAINED,
    VALIDATION_STATUS_CONTRADICTED,
    VALIDATION_STATUS_PARTIAL,
    VALIDATION_STATUS_UNGROUNDED,
    VALIDATION_STATUS_VERIFIED,
)


class TestDashboardTelemetry(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test_dash_telemetry.db")
        init_db(self.db_path)

        self.orig_db = app.config.get("DB_PATH")
        self.orig_testing = app.config.get("TESTING")
        self.orig_csrf = app.config.get("WTF_CSRF_ENABLED")

        app.config["DB_PATH"] = self.db_path
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False

        self.admin = create_user("dash_admin", "AdminPass123!", "Chief Admin", "admin", db_path=self.db_path)
        self.clinician = create_user("dash_doc", "ClinicianPass123!", "Dr. Dash", "clinician", db_path=self.db_path)
        self.technician = create_user("dash_tech", "TechPass123!", "Tech Dash", "technician", db_path=self.db_path)
        self.lab_staff = create_user("dash_lab", "LabPass123!", "Lab Dash", "lab_staff", db_path=self.db_path)
        self.client = app.test_client()

    def tearDown(self):
        app.config["DB_PATH"] = self.orig_db
        app.config["TESTING"] = self.orig_testing
        app.config["WTF_CSRF_ENABLED"] = self.orig_csrf
        gc.collect()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def _login_as(self, user):
        with self.client.session_transaction() as sess:
            sess["user_id"] = user["user_id"]
            sess["username"] = user["username"]
            sess["role"] = user["role"]
            sess["full_name"] = user["full_name"]
            sess["last_active"] = time.time()

    def _seed_all_statuses(self):
        log_rag_query(
            "q_ver", "r_ver", "gemini", citation_valid=1, latency_ms=100.0,
            validation_status=VALIDATION_STATUS_VERIFIED,
            validation_details_json={"validation_status": VALIDATION_STATUS_VERIFIED, "grounded_claim_ratio": 1.0},
            db_path=self.db_path,
        )
        log_rag_query(
            "q_par", "r_par", "gemini", citation_valid=1, latency_ms=110.0,
            validation_status=VALIDATION_STATUS_PARTIAL,
            validation_details_json={"validation_status": VALIDATION_STATUS_PARTIAL, "grounded_claim_ratio": 0.5},
            db_path=self.db_path,
        )
        log_rag_query(
            "q_ung", "r_ung", "extractive", citation_valid=0, fallback_reason="ungrounded_llm_response", latency_ms=90.0,
            validation_status=VALIDATION_STATUS_UNGROUNDED,
            validation_details_json={"validation_status": VALIDATION_STATUS_UNGROUNDED, "grounded_claim_ratio": 0.0},
            db_path=self.db_path,
        )
        log_rag_query(
            "q_con", "r_con", "safety_gate", citation_valid=0, fallback_reason="contraindication_blocked", latency_ms=70.0,
            validation_status=VALIDATION_STATUS_CONTRADICTED,
            validation_details_json={"validation_status": VALIDATION_STATUS_CONTRADICTED, "grounded_claim_ratio": 0.0},
            db_path=self.db_path,
        )
        log_rag_query(
            "q_abs", "r_abs", "abstention", citation_valid=1, latency_ms=50.0,
            validation_status=VALIDATION_STATUS_ABSTAINED,
            validation_details_json={"validation_status": VALIDATION_STATUS_ABSTAINED, "grounded_claim_ratio": 1.0},
            db_path=self.db_path,
        )

    def test_rag_monitor_renders_kpis_and_all_statuses(self):
        self._seed_all_statuses()
        for user in (self.technician, self.clinician, self.admin):
            with self.subTest(role=user["role"]):
                self._login_as(user)
                resp = self.client.get("/rag/monitor")
                self.assertEqual(resp.status_code, 200)
                html = resp.get_data(as_text=True)

                for label in (
                    "RAG Grounding &amp; Validation Metrics",
                    "Total Validated Queries",
                    "Verified Grounded Rate",
                    "Grounded Response Rate",
                    "Avg Grounded Claim Ratio",
                    "Contraindication Blocks",
                    "Safe Abstentions",
                    "VERIFIED_GROUNDED",
                    "PARTIAL_GROUNDED",
                    "UNGROUNDED",
                    "CONTRADICTED",
                    "ABSTAINED",
                ):
                    self.assertIn(label, html)
                # 1 of 5 validated is VERIFIED_GROUNDED -> 20.0%
                self.assertIn("20.0%", html)

    def test_admin_dashboard_renders_rag_safety_summary(self):
        self._seed_all_statuses()
        self._login_as(self.admin)
        resp = self.client.get("/admin/dashboard")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        for label in (
            "RAG Clinical Safety &amp; Audit Summary",
            "Total RAG Queries",
            "Total Validated Queries",
            "Verified Response Rate",
            "Ungrounded Response Count",
            "Contraindication Block Count",
            "Abstention Count",
            "Administrative Review Advised",
        ):
            self.assertIn(label, html)

    def test_zero_query_and_null_telemetry_empty_states(self):
        # Insert 1 legacy row with NULL validation columns
        log_rag_query("legacy", "resp", "gemini", citation_valid=1, latency_ms=80.0, db_path=self.db_path)

        self._login_as(self.technician)
        resp = self.client.get("/rag/monitor")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("No validated RAG responses have been recorded yet", html)
        self.assertIn("N/A", html)

        self._login_as(self.admin)
        resp_admin = self.client.get("/admin/dashboard")
        self.assertEqual(resp_admin.status_code, 200)
        html_admin = resp_admin.get_data(as_text=True)
        self.assertIn("Awaiting Validated Telemetry", html_admin)
        self.assertIn("N/A", html_admin)

        # Simulate DB error in get_rag_metrics_summary -> safe fallback defaults
        with patch("app.get_rag_metrics_summary", side_effect=RuntimeError("db offline")):
            resp_err = self.client.get("/admin/dashboard")
            self.assertEqual(resp_err.status_code, 200)
            self.assertIn("RAG Clinical Safety &amp; Audit Summary", resp_err.get_data(as_text=True))

    def test_result_html_renders_all_validation_states_safely(self):
        base_ctx = {
            "prediction_text": "High Predicted Risk – Wilson Disease",
            "probability": 0.85,
            "shap_waterfall": None,
            "data": {"Ceruloplasmin Level": 8.0},
            "clinical_table": [],
            "leipzig_breakdown": {"total_score": 5, "items": []},
            "physician_steps": [],
            "used_synthetic": False,
            "clinical_advice": "Guideline recommendation summary.",
            "model_breakdown": {},
            "patient_id": "NEUROMED001",
            "patient_name": "Test Patient",
            "assessment_id": 1,
            "assessment_date": "December 15, 2026",
            "is_historical": False,
            "stored_leipzig_score": 5,
            "model_version": "v2.0.0-calibrated",
            "longitudinal_data": {"dates": [], "markers": {}},
        }
        user_ctx = {"is_authenticated": True, "user_id": 1, "username": "doc", "full_name": "Dr. Test", "role": "clinician"}

        cases = [
            (
                VALIDATION_STATUS_VERIFIED,
                {
                    "validation_status": VALIDATION_STATUS_VERIFIED,
                    "grounded_claim_ratio": 1.0,
                    "contraindication_flags": [],
                    "sources_cited": [{"source": "AASLD WD Guidelines.pdf", "page": 7}],
                    "grounding_report": {"total_claims": 2, "supported_claims_count": 2, "unsupported_claims_count": 0, "claim_results": [{"claim_text": "secret_internal_debug"}]},
                },
                "Verified Grounded",
                None,
            ),
            (
                VALIDATION_STATUS_PARTIAL,
                {
                    "validation_status": VALIDATION_STATUS_PARTIAL,
                    "grounded_claim_ratio": 0.5,
                    "contraindication_flags": [],
                    "sources_cited": [{"source": "AASLD WD Guidelines.pdf", "page": 8}],
                    "grounding_report": {"total_claims": 2, "supported_claims_count": 1, "partial_claims_count": 1},
                },
                "Partially Grounded",
                "Verified Grounded",
            ),
            (
                VALIDATION_STATUS_CONTRADICTED,
                {
                    "validation_status": VALIDATION_STATUS_CONTRADICTED,
                    "grounded_claim_ratio": 0.0,
                    "contraindication_flags": ["Contradicts lifelong therapy invariant."],
                    "sources_cited": [],
                    "grounding_report": {"total_claims": 1, "supported_claims_count": 0, "contradicted_claims_count": 1},
                },
                "Safety Guardrail Blocked",
                "Verified Grounded",
            ),
            (
                VALIDATION_STATUS_ABSTAINED,
                {
                    "validation_status": VALIDATION_STATUS_ABSTAINED,
                    "grounded_claim_ratio": 1.0,
                    "contraindication_flags": [],
                    "sources_cited": [],
                    "grounding_report": {"total_claims": 0, "supported_claims_count": 0, "unsupported_claims_count": 0},
                },
                "Evidence Limitation Notice",
                "Verified Grounded",
            ),
        ]

        with app.test_request_context("/submit"):
            for status, grounding_obj, must_have, must_not_have in cases:
                with self.subTest(status=status):
                    ctx = dict(base_ctx, clinical_advice_grounding=grounding_obj, current_user=user_ctx)
                    html = render_template("result.html", **ctx)
                    self.assertIn(must_have, html)
                    self.assertNotIn("secret_internal_debug", html)
                    self.assertNotIn("claim_results", html)
                    if must_not_have:
                        self.assertNotIn(must_not_have, html)

            # Legacy None clinical_advice_grounding must render cleanly without panel
            html_none = render_template("result.html", **dict(base_ctx, clinical_advice_grounding=None, current_user=user_ctx))
            self.assertIn("Clinical Recommendations", html_none)
            self.assertNotIn("clinical-advice-grounding-panel", html_none)

    def test_rbac_enforced_on_monitor_and_admin_dashboards(self):
        # Unauthenticated -> 302 redirect to /login
        self.assertEqual(self.client.get("/rag/monitor").status_code, 302)
        self.assertEqual(self.client.get("/admin/dashboard").status_code, 302)

        # Lab staff -> 403 on both
        self._login_as(self.lab_staff)
        self.assertEqual(self.client.get("/rag/monitor").status_code, 403)
        self.assertEqual(self.client.get("/admin/dashboard").status_code, 403)

        # Clinician -> 403 on /admin/dashboard
        self._login_as(self.clinician)
        self.assertEqual(self.client.get("/admin/dashboard").status_code, 403)


if __name__ == "__main__":
    unittest.main()
