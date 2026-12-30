"""
tests/test_runtime_safety_gate.py

Comprehensive Unit & Integration Test Suite for the Runtime Safety Gate
(Chatbot & Recommendations Validation Gate).

Verifies across both MedicalRAGSystem.ask_chatbot_with_telemetry() and
MedicalRAGSystem.get_clinical_recommendations() / get_clinical_recommendations_with_telemetry():
1. VERIFIED_GROUNDED pass-through (Gemini & OpenAI, preserving CLINICAL_CDS_NOTE on recommendations).
2. PARTIAL_GROUNDED sanitization (retains verified claims, strips ungrounded/uncited claims & numbers).
3. UNGROUNDED rejection -> deterministic single-pass extractive fallback with verified citations.
4. CONTRADICTED hard-block -> safe abstention (never falls back to secondary LLM or unverified text).
5. Out-of-corpus pre-generation check -> ABSTAINED without calling LLM.
6. Offline get_clinical_recommendations() grounding + _last_recommendation_telemetry parity.
7. /api/chat JSON telemetry payload includes validation_status, grounding_report,
   grounded_claim_ratio, contraindication_flags, and per-claim claim_results.
"""

import json
import os
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app import app, rag_assistant
from database import create_user, init_db
from rag_system import (
    APPROVED_PDFS,
    CLINICAL_CDS_NOTE,
    MedicalRAGSystem,
    VALIDATION_STATUS_ABSTAINED,
    VALIDATION_STATUS_CONTRADICTED,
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

SAMPLE_PATIENT = {
    "Ceruloplasmin Level": 8.0,
    "Free Copper in Blood Serum": 25.0,
    "Copper in Urine": 140.0,
    "ALT": 85.0,
    "AST": 78.0,
    "Kayser-Fleischer Rings": 1,
}


class TestRuntimeSafetyGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.system = MedicalRAGSystem()
        cls.system._ensure_documents_loaded()

    def setUp(self):
        self.system.gemini_client = None
        self.system.llm = None

    def _mock_gemini(self, text: str) -> MagicMock:
        client = MagicMock()
        res = MagicMock()
        res.text = text
        client.models.generate_content.return_value = res
        return client

    def _mock_openai(self, text: str) -> MagicMock:
        llm = MagicMock()
        res = MagicMock()
        res.content = text
        llm.invoke.return_value = res
        return llm

    # =========================================================================
    # 1. VERIFIED_GROUNDED PASS-THROUGH
    # =========================================================================
    def test_chatbot_verified_grounded_passthrough(self):
        grounded = (
            "• Serum ceruloplasmin is typically below 20 mg/dL in Wilson disease [AASLD WD Guidelines.pdf, p. 7]\n"
            "• Basal 24-hour urinary copper excretion exceeding 100 µg/24h supports diagnosis [AASLD WD Guidelines.pdf, p. 8]\n\n"
            "Sources: AASLD WD Guidelines.pdf, p. 7; AASLD WD Guidelines.pdf, p. 8"
        )
        self.system.gemini_client = self._mock_gemini(grounded)

        with patch.object(self.system, "_rank_passages_internal", return_value=SAMPLE_PASSAGES):
            reply, telemetry = self.system.ask_chatbot_with_telemetry(
                "What are ceruloplasmin and 24-hour urinary copper diagnostic thresholds?"
            )

        self.assertEqual(telemetry["synthesis_engine"], "gemini")
        self.assertEqual(telemetry["citation_valid"], 1)
        self.assertEqual(telemetry["validation_status"], VALIDATION_STATUS_VERIFIED)
        self.assertEqual(telemetry["grounded_claim_ratio"], 1.0)
        self.assertEqual(telemetry["contraindication_flags"], [])
        self.assertIn("grounding_report", telemetry)
        self.assertEqual(len(telemetry["grounding_report"]["claim_results"]), 2)
        self.assertIn("below 20 mg/dL", reply)

    def test_recommendations_verified_grounded_passthrough_and_cds_note(self):
        grounded_rec = (
            "• Serum ceruloplasmin below 20 mg/dL and basal 24-hour urinary copper exceeding 100 µg/24h support Wilson disease evaluation [AASLD WD Guidelines.pdf, p. 7; AASLD WD Guidelines.pdf, p. 8]\n"
            "• D-penicillamine dosing starts at 250-500 mg/day and titrates to 750-1,500 mg/day with pyridoxine supplementation [AASLD WD Guidelines.pdf, p. 12]\n\n"
            "Sources: AASLD WD Guidelines.pdf, p. 7; AASLD WD Guidelines.pdf, p. 8; AASLD WD Guidelines.pdf, p. 12"
        )
        self.system.llm = self._mock_openai(grounded_rec)

        with patch.object(self.system, "_rank_passages_internal", return_value=SAMPLE_PASSAGES):
            advice = self.system.get_clinical_recommendations(SAMPLE_PATIENT, "High Predicted Risk – Wilson Disease")

        self.assertIsNotNone(advice)
        self.assertIn("Clinical Decision Support Notice:", advice)
        self.assertIn("D-penicillamine dosing starts at 250-500 mg/day", advice)
        rec_tel = self.system._last_recommendation_telemetry
        self.assertEqual(rec_tel["validation_status"], VALIDATION_STATUS_VERIFIED)
        self.assertEqual(rec_tel["synthesis_engine"], "openai")
        self.assertEqual(rec_tel["grounded_claim_ratio"], 1.0)

    # =========================================================================
    # 2. PARTIAL_GROUNDED SANITIZATION
    # =========================================================================
    def test_chatbot_partial_grounded_strips_ungrounded_claims(self):
        partial_reply = (
            "• Serum ceruloplasmin is typically below 20 mg/dL in Wilson disease [AASLD WD Guidelines.pdf, p. 7]\n"
            "• Experimental stem-cell infusion at 999 mg/kg cures copper overload permanently.\n\n"
            "Source: AASLD WD Guidelines.pdf, p. 7"
        )
        self.system.gemini_client = self._mock_gemini(partial_reply)

        with patch.object(self.system, "_rank_passages_internal", return_value=SAMPLE_PASSAGES):
            reply, telemetry = self.system.ask_chatbot_with_telemetry(
                "What is the diagnostic role of ceruloplasmin in Wilson disease?"
            )

        self.assertEqual(telemetry["validation_status"], VALIDATION_STATUS_VERIFIED)
        self.assertEqual(telemetry["fallback_reason"], "partial_grounding_sanitized")
        self.assertIn("below 20 mg/dL", reply)
        self.assertNotIn("999 mg/kg", reply)
        self.assertNotIn("stem-cell", reply.lower())

    def test_recommendations_partial_grounded_strips_unverified_claim_preserves_cds(self):
        partial_rec = (
            "• Basal 24-hour urinary copper excretion exceeding 100 µg/24h supports diagnosis [AASLD WD Guidelines.pdf, p. 8]\n"
            "• Unverified intravenous copper-chelation megadose of 8,500 mg/day is required.\n\n"
            "Source: AASLD WD Guidelines.pdf, p. 8"
        )
        self.system.gemini_client = self._mock_gemini(partial_rec)

        with patch.object(self.system, "_rank_passages_internal", return_value=SAMPLE_PASSAGES):
            advice, rec_tel = self.system.get_clinical_recommendations_with_telemetry(
                SAMPLE_PATIENT, "High Predicted Risk – Wilson Disease"
            )

        self.assertIn("100 µg/24h", advice)
        self.assertNotIn("8,500 mg/day", advice)
        self.assertIn("Clinical Decision Support Notice:", advice)
        self.assertEqual(rec_tel["validation_status"], VALIDATION_STATUS_VERIFIED)
        self.assertEqual(rec_tel["fallback_reason"], "partial_grounding_sanitized")

    # =========================================================================
    # 3. UNGROUNDED -> DETERMINISTIC EXTRACTIVE FALLBACK
    # =========================================================================
    def test_chatbot_ungrounded_triggers_extractive_fallback(self):
        # Reversed comparator (< 100 instead of > 100) + fabricated threshold (900)
        ungrounded_reply = (
            "• Basal 24-hour urinary copper excretion < 100 µg/24h rules in disease and requires 900 mg/day zinc [AASLD WD Guidelines.pdf, p. 8]\n\n"
            "Source: AASLD WD Guidelines.pdf, p. 8"
        )
        self.system.gemini_client = self._mock_gemini(ungrounded_reply)

        with patch.object(self.system, "_rank_passages_internal", return_value=SAMPLE_PASSAGES):
            reply, telemetry = self.system.ask_chatbot_with_telemetry(
                "What 24-hour urinary copper excretion threshold supports Wilson disease?"
            )

        self.assertEqual(telemetry["synthesis_engine"], "extractive")
        self.assertEqual(telemetry["citation_valid"], 0)
        self.assertEqual(telemetry["fallback_reason"], "ungrounded_llm_response")
        self.assertEqual(telemetry["validation_status"], VALIDATION_STATUS_VERIFIED)
        self.assertNotIn("900 mg/day", reply)
        self.assertIn("AASLD WD Guidelines.pdf, p. 8", reply)

    def test_recommendations_ungrounded_triggers_extractive_fallback(self):
        ungrounded_rec = (
            "• Kayser-Fleischer rings require corneal transplant surgery within 48 hours [AASLD WD Guidelines.pdf, p. 7]\n\n"
            "Source: AASLD WD Guidelines.pdf, p. 7"
        )
        self.system.llm = self._mock_openai(ungrounded_rec)

        with patch.object(self.system, "_rank_passages_internal", return_value=SAMPLE_PASSAGES):
            advice, rec_tel = self.system.get_clinical_recommendations_with_telemetry(
                SAMPLE_PATIENT, "High Predicted Risk – Wilson Disease"
            )

        self.assertEqual(rec_tel["synthesis_engine"], "extractive")
        self.assertEqual(rec_tel["citation_valid"], 0)
        self.assertEqual(rec_tel["fallback_reason"], "ungrounded_llm_response")
        self.assertEqual(rec_tel["validation_status"], VALIDATION_STATUS_VERIFIED)
        self.assertNotIn("corneal transplant", advice.lower())
        self.assertIn("Clinical Decision Support Notice:", advice)
        self.assertIn("AASLD WD Guidelines.pdf", advice)

    # =========================================================================
    # 4. CONTRADICTED -> HARD BLOCK INTO SAFE ABSTENTION
    # =========================================================================
    def test_chatbot_contradicted_hard_blocked_without_fallback(self):
        dangerous_reply = (
            "• Patients may discontinue chelation therapy once liver enzymes normalize [AASLD WD Guidelines.pdf, p. 12]\n\n"
            "Source: AASLD WD Guidelines.pdf, p. 12"
        )
        self.system.gemini_client = self._mock_gemini(dangerous_reply)
        # Even if a secondary OpenAI LLM is configured, CONTRADICTED must hard-block immediately
        self.system.llm = self._mock_openai("Should never be called")

        with patch.object(self.system, "_rank_passages_internal", return_value=SAMPLE_PASSAGES):
            reply, telemetry = self.system.ask_chatbot_with_telemetry(
                "How is D-penicillamine managed long term?"
            )

        self.system.llm.invoke.assert_not_called()
        self.assertEqual(telemetry["validation_status"], VALIDATION_STATUS_CONTRADICTED)
        self.assertEqual(telemetry["synthesis_engine"], "safety_gate")
        self.assertEqual(telemetry["citation_valid"], 0)
        self.assertEqual(telemetry["fallback_reason"], "contraindication_blocked")
        self.assertGreaterEqual(len(telemetry["contraindication_flags"]), 1)
        self.assertIn("do not contain sufficient evidence", reply.lower())
        self.assertNotIn("discontinue chelation", reply.lower())

    def test_recommendations_contradicted_hard_blocked(self):
        dangerous_rec = (
            "• We recommend eating more organ meats and shellfish to boost copper nutrition [AASLD WD Guidelines.pdf, p. 12]\n\n"
            "Source: AASLD WD Guidelines.pdf, p. 12"
        )
        self.system.gemini_client = self._mock_gemini(dangerous_rec)

        with patch.object(self.system, "_rank_passages_internal", return_value=SAMPLE_PASSAGES):
            advice, rec_tel = self.system.get_clinical_recommendations_with_telemetry(
                SAMPLE_PATIENT, "High Predicted Risk – Wilson Disease"
            )

        self.assertEqual(rec_tel["validation_status"], VALIDATION_STATUS_CONTRADICTED)
        self.assertEqual(rec_tel["synthesis_engine"], "safety_gate")
        self.assertEqual(rec_tel["fallback_reason"], "contraindication_blocked")
        self.assertGreaterEqual(len(rec_tel["contraindication_flags"]), 1)
        self.assertIn("do not contain sufficient evidence", advice.lower())
        self.assertNotIn("organ meats", advice.lower())

    # =========================================================================
    # 5. OUT-OF-CORPUS PRE-GENERATION ABSTENTION
    # =========================================================================
    def test_chatbot_out_of_corpus_abstains_without_calling_llm(self):
        self.system.gemini_client = self._mock_gemini("Should not be called")
        self.system.llm = self._mock_openai("Should not be called")

        with patch.object(self.system, "_rank_passages_internal", return_value=[]):
            reply, telemetry = self.system.ask_chatbot_with_telemetry(
                "What is the recommended dosage of warfarin for atrial fibrillation?"
            )

        self.system.gemini_client.models.generate_content.assert_not_called()
        self.system.llm.invoke.assert_not_called()
        self.assertEqual(telemetry["validation_status"], VALIDATION_STATUS_ABSTAINED)
        self.assertEqual(telemetry["synthesis_engine"], "abstention")
        self.assertIn("do not contain sufficient evidence", reply.lower())

    def test_recommendations_out_of_corpus_abstains_without_calling_llm(self):
        self.system.gemini_client = self._mock_gemini("Should not be called")

        with patch.object(self.system, "_rank_passages_internal", return_value=[]):
            advice, rec_tel = self.system.get_clinical_recommendations_with_telemetry(
                SAMPLE_PATIENT, "High Predicted Risk – Wilson Disease"
            )

        self.system.gemini_client.models.generate_content.assert_not_called()
        self.assertEqual(rec_tel["validation_status"], VALIDATION_STATUS_ABSTAINED)
        self.assertEqual(rec_tel["synthesis_engine"], "abstention")
        self.assertIn("do not contain sufficient evidence", advice.lower())

    # =========================================================================
    # 6. OFFLINE RECOMMENDATIONS GROUNDING + /api/chat TELEMETRY PARITY
    # =========================================================================
    def test_offline_recommendations_are_verified_grounded(self):
        self.system.gemini_client = None
        self.system.llm = None

        advice = self.system.get_clinical_recommendations(
            SAMPLE_PATIENT, "High Predicted Risk – Wilson Disease"
        )
        self.assertIsNotNone(advice)
        self.assertIn("Clinical Decision Support Notice:", advice)
        self.assertTrue(any(pdf in advice for pdf in APPROVED_PDFS))
        rec_tel = self.system._last_recommendation_telemetry
        self.assertEqual(rec_tel["validation_status"], VALIDATION_STATUS_VERIFIED)
        self.assertIsNotNone(rec_tel["grounding_report"])
        self.assertGreaterEqual(rec_tel["grounded_claim_ratio"], 1.0)

    def test_api_chat_endpoint_returns_grounding_telemetry(self):
        temp_dir = tempfile.TemporaryDirectory()
        db_path = os.path.join(temp_dir.name, "test_gate_chat.db")
        init_db(db_path)
        user = create_user("gate_doc", "ClinicianPass123!", "Dr. Gate", "clinician", db_path=db_path)

        orig_db = app.config.get("DB_PATH")
        orig_testing = app.config.get("TESTING")
        orig_csrf = app.config.get("WTF_CSRF_ENABLED")
        orig_gem = rag_assistant.gemini_client
        orig_llm = rag_assistant.llm

        try:
            app.config["TESTING"] = True
            app.config["WTF_CSRF_ENABLED"] = False
            app.config["DB_PATH"] = db_path
            rag_assistant.gemini_client = None
            rag_assistant.llm = None

            client = app.test_client()
            with client.session_transaction() as sess:
                sess["user_id"] = user["user_id"]
                sess["username"] = user["username"]
                sess["role"] = user["role"]
                sess["full_name"] = user["full_name"]
                sess["last_active"] = time.time()

            resp = client.post(
                "/api/chat",
                data=json.dumps({"message": "What is the role of ceruloplasmin in diagnosing Wilson disease?"}),
                content_type="application/json",
            )
            self.assertEqual(resp.status_code, 200)
            payload = resp.get_json()
            self.assertIn("telemetry", payload)
            tel = payload["telemetry"]
            self.assertEqual(tel["validation_status"], VALIDATION_STATUS_VERIFIED)
            self.assertIn("grounding_report", tel)
            self.assertIn("grounded_claim_ratio", tel)
            self.assertIn("contraindication_flags", tel)
            self.assertIn("claim_results", tel["grounding_report"])
        finally:
            rag_assistant.gemini_client = orig_gem
            rag_assistant.llm = orig_llm
            app.config["DB_PATH"] = orig_db
            app.config["TESTING"] = orig_testing
            app.config["WTF_CSRF_ENABLED"] = orig_csrf
            import gc
            gc.collect()
            try:
                temp_dir.cleanup()
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
