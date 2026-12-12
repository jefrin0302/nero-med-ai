"""
tests/test_simplify.py

Automated tests for the isolated /api/rag/simplify capability
shared by the Report Chatbot and Document Analyzer RAG chatbots.
"""

import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from app import app
from database import create_user, init_db
from rag_simplify import SIMPLIFY_SYSTEM_PROMPT, get_simplifier_service


class TestRagSimplify(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.test_db = os.path.join(self.temp_dir, "test_simplify.db")
        init_db(self.test_db)

        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        app.config["DB_PATH"] = self.test_db

        self.admin = create_user("chief_doc", "ChiefPass123!@", "Dr. Chief", "admin", db_path=self.test_db)
        self.clinician = create_user("dr_jones", "ClinicianPass123!@", "Dr. Jones", "clinician", db_path=self.test_db)
        self.lab_staff = create_user("lab_tech", "LabPass123!@", "Lab Tech", "lab_staff", db_path=self.test_db)
        self.technician = create_user("rag_tech", "TechPass123!@", "RAG Tech", "technician", db_path=self.test_db)

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _login(self, username, password, endpoint="/login"):
        client = app.test_client()
        res = client.post(endpoint, data={"username": username, "password": password}, follow_redirects=False)
        self.assertIn(res.status_code, (200, 302))
        return client

    def test_rbac_enforcement(self):
        anon = app.test_client()
        self.assertEqual(anon.post("/api/rag/simplify", json={"original_answer": "Test"}).status_code, 401)

        lab = self._login("lab_tech", "LabPass123!@", "/lab/login")
        self.assertEqual(lab.post("/api/rag/simplify", json={"original_answer": "Test"}).status_code, 403)

        tech = self._login("rag_tech", "TechPass123!@", "/technician/login")
        self.assertEqual(tech.post("/api/rag/simplify", json={"original_answer": "Test"}).status_code, 403)

    def test_empty_input_rejected(self):
        clin = self._login("dr_jones", "ClinicianPass123!@", "/login")
        res = clin.post("/api/rag/simplify", json={"original_answer": "   "})
        self.assertEqual(res.status_code, 400)
        self.assertFalse(res.get_json()["success"])

    def test_strict_prompt_contains_grounding_rules(self):
        self.assertIn("Keep the exact same meaning, facts, and numbers", SIMPLIFY_SYSTEM_PROMPT)
        self.assertIn("Do NOT introduce any new information", SIMPLIFY_SYSTEM_PROMPT)
        self.assertIn("short sentences or bullet points", SIMPLIFY_SYSTEM_PROMPT)

    def test_llm_simplify_preserves_context_and_calls_gemini(self):
        clin = self._login("dr_jones", "ClinicianPass123!@", "/login")
        svc = get_simplifier_service()
        orig_init = svc._initialized
        orig_gem = svc._gemini_client
        orig_oa = svc._openai_llm
        try:
            mock_gem = MagicMock()
            mock_gem.models.generate_content.return_value = SimpleNamespace(
                text="- Trientine dose is 500 mg twice daily.\n- Monitor urinary copper every 6 months."
            )
            svc._initialized = True
            svc._gemini_client = mock_gem
            svc._openai_llm = None

            res = clin.post(
                "/api/rag/simplify",
                json={
                    "original_answer": "In patients intolerant to D-penicillamine, Trientine is initiated at 500 mg twice daily alongside 24-hour urinary copper monitoring every 6 months.",
                    "context_chunks": [{"snippet": "Trientine 500 mg BID; monitor 24h urinary copper q6m."}],
                },
            )
            self.assertEqual(res.status_code, 200)
            payload = res.get_json()
            self.assertTrue(payload["success"])
            self.assertIn("500 mg", payload["simplified_text"])
            self.assertTrue(payload["engine"].startswith("gemini:"))
            mock_gem.models.generate_content.assert_called_once()
        finally:
            svc._initialized = orig_init
            svc._gemini_client = orig_gem
            svc._openai_llm = orig_oa

    def test_deterministic_fallback_preserves_numbers_for_admin_and_clinician(self):
        admin = self._login("chief_doc", "ChiefPass123!@", "/admin/login")
        svc = get_simplifier_service()
        orig_init = svc._initialized
        orig_gem = svc._gemini_client
        orig_oa = svc._openai_llm
        try:
            svc._initialized = True
            svc._gemini_client = None
            svc._openai_llm = None

            res = admin.post(
                "/api/rag/simplify",
                json={
                    "original_answer": "Serum ceruloplasmin is 8.5 mg/dL (below 20 mg/dL threshold). Avoid high-copper foods during initial chelation."
                },
            )
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertTrue(data["success"])
            self.assertEqual(data["engine"], "extractive_simplify")
            self.assertIn("8.5 mg/dL", data["simplified_text"])
            self.assertIn("20 mg/dL", data["simplified_text"])
        finally:
            svc._initialized = orig_init
            svc._gemini_client = orig_gem
            svc._openai_llm = orig_oa

    def test_frontend_controls_present_in_both_chatbots(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "static", "js", "document_analyzer.js"), "r", encoding="utf-8") as f:
            da_js = f.read()
        with open(os.path.join(root, "templates", "result.html"), "r", encoding="utf-8") as f:
            res_html = f.read()

        for content in (da_js, res_html):
            self.assertIn("/api/rag/simplify", content)
            self.assertIn("Simplifying...", content)
            self.assertIn("Simple Explanation", content)


if __name__ == "__main__":
    unittest.main()
