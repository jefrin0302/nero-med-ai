"""
tests/test_validation_telemetry_persistence.py

Unit & Integration Test Suite for Validation Telemetry & Audit Persistence:
1. Idempotent SQLite migration on legacy rag_query_logs tables missing
   validation_status and validation_details_json (preserving existing rows).
2. End-to-end persistence into rag_query_logs from /api/chat across
   VERIFIED_GROUNDED, UNGROUNDED (extractive fallback), CONTRADICTED, and ABSTAINED.
3. get_rag_metrics_summary() aggregation across mixed legacy (NULL) and validated rows.
4. /api/chat JSON telemetry schema (both top-level and inside telemetry) while
   preserving existing RBAC (401/403) and CSRF (400) enforcement.
"""

import gc
import json
import os
import re
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app import app, rag_assistant
from database import (
    create_user,
    get_rag_metrics_summary,
    get_recent_rag_queries,
    init_db,
    log_rag_query,
)
from rag_system import (
    VALIDATION_STATUS_ABSTAINED,
    VALIDATION_STATUS_CONTRADICTED,
    VALIDATION_STATUS_PARTIAL,
    VALIDATION_STATUS_UNGROUNDED,
    VALIDATION_STATUS_VERIFIED,
)


SAMPLE_PASSAGES = [
    "[Source: AASLD WD Guidelines.pdf | Page: 7]\n"
    "Serum ceruloplasmin is typically below 20 mg/dL in Wilson disease, though normal levels do not exclude diagnosis.",
    "[Source: AASLD WD Guidelines.pdf | Page: 8]\n"
    "Basal 24-hour urinary copper excretion exceeding 100 µg/24h supports diagnosis of Wilson disease.",
    "[Source: AASLD WD Guidelines.pdf | Page: 12]\n"
    "D-penicillamine dosing starts at 250-500 mg/day and titrates to 750-1,500 mg/day with pyridoxine supplementation.",
]


class TestValidationTelemetryPersistence(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test_telemetry.db")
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
            "tel_clinician", "ClinicianPass123!", "Dr. Telemetry", "clinician", db_path=self.db_path
        )
        self.lab_staff = create_user(
            "tel_lab", "LabStaffPass123!", "Lab Tech", "lab_staff", db_path=self.db_path
        )
        self.client = app.test_client()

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

    def _login_as(self, user):
        with self.client.session_transaction() as sess:
            sess["user_id"] = user["user_id"]
            sess["username"] = user["username"]
            sess["role"] = user["role"]
            sess["full_name"] = user["full_name"]
            sess["last_active"] = time.time()

    @staticmethod
    def _mock_gemini(text: str) -> MagicMock:
        client = MagicMock()
        res = MagicMock()
        res.text = text
        client.models.generate_content.return_value = res
        return client

    # =========================================================================
    # 1. IDEMPOTENT SQLITE MIGRATION ON LEGACY rag_query_logs
    # =========================================================================
    def test_idempotent_migration_on_legacy_rag_query_logs(self):
        legacy_db = os.path.join(self.temp_dir.name, "legacy.db")
        conn = sqlite3.connect(legacy_db)
        conn.execute("""
            CREATE TABLE rag_query_logs (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                username TEXT,
                session_id TEXT,
                query_text TEXT NOT NULL,
                response_text TEXT NOT NULL,
                synthesis_engine TEXT NOT NULL,
                citation_valid INTEGER NOT NULL DEFAULT 1,
                fallback_reason TEXT,
                retrieved_passages_count INTEGER DEFAULT 0,
                sources_cited_json TEXT,
                latency_ms REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        conn.execute("""
            INSERT INTO rag_query_logs (
                username, query_text, response_text, synthesis_engine, citation_valid, latency_ms
            ) VALUES ('old_doc', 'Legacy query', 'Legacy response', 'gemini', 1, 95.5);
        """)
        conn.commit()
        conn.close()

        # Run init_db twice to verify idempotency and row preservation
        init_db(legacy_db)
        init_db(legacy_db)

        conn2 = sqlite3.connect(legacy_db)
        conn2.row_factory = sqlite3.Row
        cols = [r["name"] for r in conn2.execute("PRAGMA table_info(rag_query_logs);").fetchall()]
        self.assertIn("validation_status", cols)
        self.assertIn("validation_details_json", cols)

        rows = conn2.execute("SELECT * FROM rag_query_logs;").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["query_text"], "Legacy query")
        self.assertEqual(rows[0]["response_text"], "Legacy response")
        self.assertIsNone(rows[0]["validation_status"])
        self.assertIsNone(rows[0]["validation_details_json"])
        conn2.close()

        # Confirm metrics handle pre-existing NULL rows safely
        summary = get_rag_metrics_summary(db_path=legacy_db)
        self.assertEqual(summary["total_queries"], 1)
        self.assertEqual(summary["validated_queries_count"], 0)
        self.assertEqual(summary["verified_grounded_rate"], 0.0)

    # =========================================================================
    # 2. END-TO-END PERSISTENCE IN rag_query_logs ACROSS STATUSES
    # =========================================================================
    def test_api_chat_persists_all_validation_statuses(self):
        self._login_as(self.clinician)

        # A. VERIFIED_GROUNDED
        verified_reply = (
            "• Serum ceruloplasmin is typically below 20 mg/dL in Wilson disease [AASLD WD Guidelines.pdf, p. 7]\n\n"
            "Source: AASLD WD Guidelines.pdf, p. 7"
        )
        rag_assistant.gemini_client = self._mock_gemini(verified_reply)
        with patch.object(rag_assistant, "_rank_passages_internal", return_value=SAMPLE_PASSAGES):
            r_ver = self.client.post(
                "/api/chat",
                json={"message": "What is the ceruloplasmin cutoff in Wilson disease?"},
            )
        self.assertEqual(r_ver.status_code, 200)
        d_ver = r_ver.get_json()
        self.assertEqual(d_ver["validation_status"], VALIDATION_STATUS_VERIFIED)
        self.assertEqual(d_ver["telemetry"]["validation_status"], VALIDATION_STATUS_VERIFIED)
        self.assertEqual(d_ver["grounded_claim_ratio"], 1.0)
        self.assertEqual(d_ver["contraindication_flags"], [])
        self.assertIsInstance(d_ver["grounding_report"], dict)

        # B. UNGROUNDED -> Extractive fallback (re-validated as VERIFIED_GROUNDED with fallback_reason)
        ungrounded_reply = (
            "• Basal 24-hour urinary copper excretion < 100 µg/24h is normal and requires 900 mg/day zinc [AASLD WD Guidelines.pdf, p. 8]\n\n"
            "Source: AASLD WD Guidelines.pdf, p. 8"
        )
        rag_assistant.gemini_client = self._mock_gemini(ungrounded_reply)
        with patch.object(rag_assistant, "_rank_passages_internal", return_value=SAMPLE_PASSAGES):
            r_un = self.client.post(
                "/api/chat",
                json={"message": "What 24-hour urinary copper threshold supports Wilson disease?"},
            )
        self.assertEqual(r_un.status_code, 200)
        d_un = r_un.get_json()
        self.assertEqual(d_un["telemetry"]["synthesis_engine"], "extractive")
        self.assertEqual(d_un["telemetry"]["fallback_reason"], "ungrounded_llm_response")
        self.assertEqual(d_un["validation_status"], VALIDATION_STATUS_VERIFIED)

        # C. CONTRADICTED -> Hard block
        contra_reply = (
            "• Patients may discontinue chelation therapy once liver enzymes normalize [AASLD WD Guidelines.pdf, p. 12]\n\n"
            "Source: AASLD WD Guidelines.pdf, p. 12"
        )
        rag_assistant.gemini_client = self._mock_gemini(contra_reply)
        with patch.object(rag_assistant, "_rank_passages_internal", return_value=SAMPLE_PASSAGES):
            r_con = self.client.post(
                "/api/chat",
                json={"message": "How should D-penicillamine be managed?"},
            )
        self.assertEqual(r_con.status_code, 200)
        d_con = r_con.get_json()
        self.assertEqual(d_con["validation_status"], VALIDATION_STATUS_CONTRADICTED)
        self.assertGreaterEqual(len(d_con["contraindication_flags"]), 1)

        # D. ABSTAINED -> Out-of-corpus empty retrieval
        rag_assistant.gemini_client = self._mock_gemini("Should not be called")
        with patch.object(rag_assistant, "_rank_passages_internal", return_value=[]):
            r_abs = self.client.post(
                "/api/chat",
                json={"message": "What is the recommended dosage of warfarin for atrial fibrillation?"},
            )
        self.assertEqual(r_abs.status_code, 200)
        d_abs = r_abs.get_json()
        self.assertEqual(d_abs["validation_status"], VALIDATION_STATUS_ABSTAINED)

        # Verify persisted rows in rag_query_logs
        logs = get_recent_rag_queries(limit=10, db_path=self.db_path)
        self.assertEqual(len(logs), 4)

        by_status = [row["validation_status"] for row in logs]
        self.assertEqual(
            by_status,
            [
                VALIDATION_STATUS_ABSTAINED,
                VALIDATION_STATUS_CONTRADICTED,
                VALIDATION_STATUS_VERIFIED,
                VALIDATION_STATUS_VERIFIED,
            ],
        )
        for row in logs:
            self.assertIsNotNone(row["validation_details_json"])
            parsed = json.loads(row["validation_details_json"])
            self.assertEqual(parsed["validation_status"], row["validation_status"])
            self.assertIn("claim_results", parsed)

        contra_details = json.loads(logs[1]["validation_details_json"])
        self.assertGreaterEqual(len(contra_details["contraindication_flags"]), 1)

    def test_log_rag_query_handles_various_detail_types_without_typeerror(self):
        # None, pre-serialized string, and dict with non-JSON objects
        id1 = log_rag_query("q1", "r1", "gemini", validation_status=None, validation_details_json=None, db_path=self.db_path)
        id2 = log_rag_query(
            "q2",
            "r2",
            "extractive",
            validation_status=VALIDATION_STATUS_UNGROUNDED,
            validation_details_json='{"validation_status":"UNGROUNDED","grounded_claim_ratio":0.0}',
            db_path=self.db_path,
        )
        id3 = log_rag_query(
            "q3",
            "r3",
            "gemini",
            validation_details_json={"validation_status": VALIDATION_STATUS_PARTIAL, "grounded_claim_ratio": 0.5},
            db_path=self.db_path,
        )
        self.assertGreater(id1, 0)
        self.assertGreater(id2, id1)
        self.assertGreater(id3, id2)

        logs = get_recent_rag_queries(limit=5, db_path=self.db_path)
        self.assertEqual(logs[0]["validation_status"], VALIDATION_STATUS_PARTIAL)
        self.assertEqual(logs[1]["validation_status"], VALIDATION_STATUS_UNGROUNDED)
        self.assertIsNone(logs[2]["validation_details_json"])

    # =========================================================================
    # 3. get_rag_metrics_summary() AGGREGATION ACROSS LEGACY + VALIDATED ROWS
    # =========================================================================
    def test_metrics_summary_aggregation_with_legacy_and_validated_rows(self):
        # 1 legacy row (NULL validation columns)
        log_rag_query("legacy q", "legacy a", "gemini", citation_valid=1, latency_ms=100.0, db_path=self.db_path)
        # 2 VERIFIED_GROUNDED rows
        log_rag_query(
            "q ver 1",
            "a ver 1",
            "gemini",
            citation_valid=1,
            latency_ms=120.0,
            validation_status=VALIDATION_STATUS_VERIFIED,
            validation_details_json={"validation_status": VALIDATION_STATUS_VERIFIED, "grounded_claim_ratio": 1.0},
            db_path=self.db_path,
        )
        log_rag_query(
            "q ver 2",
            "a ver 2",
            "gemini",
            citation_valid=1,
            latency_ms=140.0,
            validation_status=VALIDATION_STATUS_VERIFIED,
            validation_details_json={"validation_status": VALIDATION_STATUS_VERIFIED, "grounded_claim_ratio": 1.0},
            db_path=self.db_path,
        )
        # 1 CONTRADICTED row
        log_rag_query(
            "q contra",
            "a contra",
            "safety_gate",
            citation_valid=0,
            fallback_reason="contraindication_blocked",
            latency_ms=80.0,
            validation_status=VALIDATION_STATUS_CONTRADICTED,
            validation_details_json={"validation_status": VALIDATION_STATUS_CONTRADICTED, "grounded_claim_ratio": 0.0},
            db_path=self.db_path,
        )
        # 1 ABSTAINED row with malformed details JSON (must not crash)
        log_rag_query(
            "q abs",
            "a abs",
            "abstention",
            citation_valid=1,
            latency_ms=60.0,
            validation_status=VALIDATION_STATUS_ABSTAINED,
            validation_details_json="{not-valid-json",
            db_path=self.db_path,
        )

        summary = get_rag_metrics_summary(db_path=self.db_path)
        self.assertEqual(summary["total_queries"], 5)
        self.assertEqual(summary["validated_queries_count"], 4)
        self.assertEqual(summary["validation_status_counts"][VALIDATION_STATUS_VERIFIED], 2)
        self.assertEqual(summary["validation_status_counts"][VALIDATION_STATUS_CONTRADICTED], 1)
        self.assertEqual(summary["validation_status_counts"][VALIDATION_STATUS_ABSTAINED], 1)
        self.assertEqual(summary["validation_status_counts"][VALIDATION_STATUS_UNGROUNDED], 0)
        self.assertEqual(summary["contraindication_block_count"], 1)
        self.assertEqual(summary["abstention_count"], 1)
        # 2 of 4 validated queries are VERIFIED_GROUNDED -> 50.0%
        self.assertEqual(summary["verified_grounded_rate"], 50.0)
        self.assertEqual(summary["grounded_response_rate"], 50.0)
        # Valid JSON ratios: (1.0 + 1.0 + 0.0) / 3 = 0.6667
        self.assertAlmostEqual(summary["avg_grounded_claim_ratio"], 0.6667, places=4)

    # =========================================================================
    # 4. RBAC & CSRF ENFORCEMENT PRESERVED ON /api/chat
    # =========================================================================
    def test_api_chat_rbac_and_csrf_preserved(self):
        # Unauthenticated -> 401
        r_unauth = self.client.post("/api/chat", json={"message": "What is Ceruloplasmin?"})
        self.assertEqual(r_unauth.status_code, 401)

        # Lab staff role -> 403
        self._login_as(self.lab_staff)
        r_lab = self.client.post("/api/chat", json={"message": "What is Ceruloplasmin?"})
        self.assertEqual(r_lab.status_code, 403)

        # CSRF enforced when TESTING=False & WTF_CSRF_ENABLED=True
        app.config["TESTING"] = False
        app.config["WTF_CSRF_ENABLED"] = True
        self._login_as(self.clinician)

        r_no_csrf = self.client.post("/api/chat", json={"message": "What is Ceruloplasmin?"})
        self.assertEqual(r_no_csrf.status_code, 400)
        self.assertIn("CSRF", r_no_csrf.get_json().get("error", ""))

        # Valid CSRF token -> 200 with persisted telemetry
        self.client.get("/home")
        with self.client.session_transaction() as sess:
            csrf_tok = sess.get("_csrf_token", "")

        with patch.object(rag_assistant, "_rank_passages_internal", return_value=[]):
            r_ok = self.client.post(
                "/api/chat",
                json={"message": "What is warfarin dose?"},
                headers={"X-CSRFToken": csrf_tok},
            )
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.get_json()["validation_status"], VALIDATION_STATUS_ABSTAINED)


if __name__ == "__main__":
    unittest.main()
