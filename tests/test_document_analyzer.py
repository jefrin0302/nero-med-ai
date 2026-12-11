"""
tests/test_document_analyzer.py

Isolated automated test suite for the standalone RAG-based Document Analyzer:
1. RBAC enforcement (clinician & admin allowed; lab_staff, technician, unauthenticated denied).
2. Navigation tab presence in Clinician and Chief Doctor portals, and absence for Lab Staff / Technician.
3. TXT, DOCX, and PDF extraction, overlapping chunking, and invalid-file rejection.
4. Strict session/user vector store isolation (no cross-session document leakage).
5. Context-only grounding prompt and clear/reset lifecycle.
"""

import io
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from app import app
from database import create_user, init_db
from document_analyzer.rag_service import (
    DocumentAnalyzerService,
    STRICT_SYSTEM_PROMPT,
    chunk_document_pages,
    extract_document_pages,
)


def _build_minimal_pdf_bytes(pages_text):
    """Builds a minimal valid multi-page PDF byte stream readable by pypdf."""
    objects = []
    # 1: Catalog, 2: Pages
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")

    page_obj_nums = []
    content_obj_nums = []
    next_num = 3
    font_num = 3 + len(pages_text) * 2

    for _ in pages_text:
        page_obj_nums.append(next_num)
        content_obj_nums.append(next_num + 1)
        next_num += 2

    kids_str = " ".join(f"{n} 0 R" for n in page_obj_nums).encode("ascii")
    objects.append(b"<< /Type /Pages /Kids [ " + kids_str + b" ] /Count " + str(len(pages_text)).encode("ascii") + b" >>")

    for idx, text in enumerate(pages_text):
        p_num = page_obj_nums[idx]
        c_num = content_obj_nums[idx]
        safe_txt = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe_txt}) Tj ET".encode("latin-1", errors="replace")
        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_num} 0 R >> >> /Contents {c_num} 0 R >>"
        ).encode("ascii")
        content_dict = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )
        objects.append(page_dict)
        objects.append(content_dict)

    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{i} 0 obj\n".encode("ascii"))
        out.extend(obj)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _build_docx_bytes(paragraphs, table_rows=None):
    import docx

    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class TestDocumentAnalyzer(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.test_db = os.path.join(self.temp_dir, "test_doc_analyzer.db")
        self.test_store = os.path.join(self.temp_dir, "doc_store")
        init_db(self.test_db)

        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        app.config["DB_PATH"] = self.test_db
        app.config["DOC_ANALYZER_STORE_ROOT"] = self.test_store
        app.config["_DOC_ANALYZER_SERVICE"] = None

        self.admin = create_user("chief_doc", "ChiefPass123!@", "Dr. Chief Admin", "admin", db_path=self.test_db)
        self.clinician = create_user("dr_jones", "ClinicianPass123!@", "Dr. Indiana Jones", "clinician", db_path=self.test_db)
        self.lab_staff = create_user("lab_tech", "LabPass123!@", "Lab Tech", "lab_staff", db_path=self.test_db)
        self.technician = create_user("rag_tech", "TechPass123!@", "RAG Tech", "technician", db_path=self.test_db)

    def tearDown(self):
        app.config.pop("DOC_ANALYZER_STORE_ROOT", None)
        app.config.pop("_DOC_ANALYZER_SERVICE", None)
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _login_client(self, username, password, endpoint="/login"):
        client = app.test_client()
        res = client.post(endpoint, data={"username": username, "password": password}, follow_redirects=False)
        self.assertIn(res.status_code, (200, 302))
        return client

    # 1. RBAC & Navigation Tests
    def test_unauthenticated_blocked(self):
        client = app.test_client()
        page_res = client.get("/document-analyzer", follow_redirects=False)
        self.assertEqual(page_res.status_code, 302)
        self.assertIn("/login", page_res.headers.get("Location", ""))

        api_res = client.get("/api/document-analyzer/status")
        self.assertEqual(api_res.status_code, 401)

    def test_lab_staff_and_technician_forbidden(self):
        lab_client = self._login_client("lab_tech", "LabPass123!@", "/lab/login")
        self.assertEqual(lab_client.get("/document-analyzer").status_code, 403)
        self.assertEqual(lab_client.get("/api/document-analyzer/status").status_code, 403)
        self.assertEqual(lab_client.post("/api/document-analyzer/chat", json={"question": "test"}).status_code, 403)

        # Lab Workstation navbar must NOT display Document Analyzer to lab_staff
        lab_page = lab_client.get("/lab/import")
        self.assertEqual(lab_page.status_code, 200)
        self.assertNotIn(b"Document Analyzer", lab_page.data)

        tech_client = self._login_client("rag_tech", "TechPass123!@", "/technician/login")
        self.assertEqual(tech_client.get("/document-analyzer").status_code, 403)
        self.assertEqual(tech_client.get("/api/document-analyzer/status").status_code, 403)

        tech_monitor = tech_client.get("/rag/monitor")
        self.assertEqual(tech_monitor.status_code, 200)
        self.assertNotIn(b"Document Analyzer", tech_monitor.data)

    def test_clinician_and_chief_doctor_access_and_nav_tabs(self):
        clin_client = self._login_client("dr_jones", "ClinicianPass123!@", "/login")
        for path in ("/", "/patients", "/document-analyzer"):
            res = clin_client.get(path)
            self.assertEqual(res.status_code, 200)
            self.assertIn(b"Document Analyzer", res.data)

        admin_client = self._login_client("chief_doc", "ChiefPass123!@", "/admin/login")
        for path in ("/admin/dashboard", "/patients", "/document-analyzer"):
            res = admin_client.get(path)
            self.assertEqual(res.status_code, 200)
            self.assertIn(b"Document Analyzer", res.data)

    # 2. Extraction & Overlapping Chunking Tests
    def test_extract_pdf_docx_txt_and_overlapping_chunks(self):
        pdf_bytes = _build_minimal_pdf_bytes([
            "Consult Note Page 1: Patient presents with Kayser-Fleischer rings.",
            "Consult Note Page 2: Start D-Penicillamine 250 mg twice daily with pyridoxine.",
        ])
        pdf_pages = extract_document_pages(pdf_bytes, "consult_note.pdf")
        self.assertEqual(len(pdf_pages), 2)
        self.assertEqual(pdf_pages[0]["page"], 1)
        self.assertIn("Kayser-Fleischer", pdf_pages[0]["text"])
        self.assertIn("D-Penicillamine", pdf_pages[1]["text"])

        docx_bytes = _build_docx_bytes(
            ["Neurology follow-up letter for Wilson disease assessment."],
            table_rows=[["Biomarker", "Value"], ["Ceruloplasmin", "8.2 mg/dL"]],
        )
        docx_pages = extract_document_pages(docx_bytes, "neuro_letter.docx")
        self.assertEqual(len(docx_pages), 1)
        self.assertIn("Ceruloplasmin | 8.2 mg/dL", docx_pages[0]["text"])

        long_txt = " ".join([f"Sentence {i}: urinary copper excretion elevated at 240 mcg/24h." for i in range(40)])
        chunks = chunk_document_pages([{"page": 1, "text": long_txt}], chunk_size=300, overlap=80)
        self.assertGreater(len(chunks), 2)
        # Verify overlap exists between chunk 1 tail and chunk 2 head
        tail_words = chunks[0]["text"].split()[-4:]
        self.assertTrue(any(w in chunks[1]["text"] for w in tail_words))

    def test_invalid_upload_rejected(self):
        clin_client = self._login_client("dr_jones", "ClinicianPass123!@", "/login")
        bad_ext = clin_client.post(
            "/api/document-analyzer/upload",
            data={"file": (io.BytesIO(b"hello"), "notes.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_ext.status_code, 400)

        empty_txt = clin_client.post(
            "/api/document-analyzer/upload",
            data={"file": (io.BytesIO(b"   \n  "), "empty.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(empty_txt.status_code, 400)

        # Verify 50 MB limit enforcement
        from document_analyzer.rag_service import MAX_UPLOAD_BYTES
        self.assertEqual(MAX_UPLOAD_BYTES, 50 * 1024 * 1024)
        oversized = b"a" * (MAX_UPLOAD_BYTES + 1)
        with self.assertRaises(ValueError) as ctx:
            extract_document_pages(oversized, "large.txt")
        self.assertIn("50 MB", str(ctx.exception))

    # 3. Session Isolation & Strict Context-Only Q&A Tests
    def test_session_isolation_and_strict_grounding(self):
        clin_a = self._login_client("dr_jones", "ClinicianPass123!@", "/login")
        clin_b = self._login_client("chief_doc", "ChiefPass123!@", "/admin/login")

        doc_a = b"Clinic Letter A: Patient Alice Mercer is prescribed Trientine 500 mg twice daily for hepatic Wilson disease."
        doc_b = b"Clinic Letter B: Patient Robert Vance is prescribed Zinc Acetate 50 mg three times daily."

        up_a = clin_a.post(
            "/api/document-analyzer/upload",
            data={"file": (io.BytesIO(doc_a), "letter_alice.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(up_a.status_code, 200)
        doc_a_id = up_a.get_json()["document"]["document_id"]

        # Session B has no document yet -> chat must fail cleanly (400) and cannot spoof doc_a_id
        chat_b_empty = clin_b.post("/api/document-analyzer/chat", json={"question": "What is Alice prescribed?"})
        self.assertEqual(chat_b_empty.status_code, 400)

        # Upload Doc B in Session B
        up_b = clin_b.post(
            "/api/document-analyzer/upload",
            data={"file": (io.BytesIO(doc_b), "letter_bob.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(up_b.status_code, 200)
        doc_b_id = up_b.get_json()["document"]["document_id"]
        self.assertNotEqual(doc_a_id, doc_b_id)

        # Session B cannot query Session A's document_id
        cross_res = clin_b.post(
            "/api/document-analyzer/chat",
            json={"question": "What is Alice prescribed?", "document_id": doc_a_id},
        )
        self.assertEqual(cross_res.status_code, 403)

        # Query Session A using deterministic offline extractive path to verify retrieval isolation
        svc = app.config["_DOC_ANALYZER_SERVICE"]
        svc._llm_initialized = True
        svc._gemini_client = None
        svc._openai_llm = None

        ans_a = clin_a.post(
            "/api/document-analyzer/chat",
            json={"question": "What medication is Alice Mercer prescribed?", "document_id": doc_a_id},
        )
        self.assertEqual(ans_a.status_code, 200)
        payload_a = ans_a.get_json()
        self.assertIn("Trientine", payload_a["answer"])
        self.assertNotIn("Zinc Acetate", payload_a["answer"])
        self.assertEqual(payload_a["sources"][0]["page"], 1)

        # Out-of-document question must state it cannot find matching information
        oos_a = clin_a.post(
            "/api/document-analyzer/chat",
            json={"question": "What was the patient's MRI brain spectroscopy lactate peak?", "document_id": doc_a_id},
        )
        self.assertEqual(oos_a.status_code, 200)
        self.assertIn("does not appear to contain", oos_a.get_json()["answer"].lower())

        # Clear Session A document and confirm status resets
        clr = clin_a.post("/api/document-analyzer/clear", json={})
        self.assertEqual(clr.status_code, 200)
        status_after = clin_a.get("/api/document-analyzer/status").get_json()
        self.assertFalse(status_after["has_document"])

        # Session B remains unaffected by Session A clearing
        status_b = clin_b.get("/api/document-analyzer/status").get_json()
        self.assertTrue(status_b["has_document"])
        self.assertEqual(status_b["document"]["document_id"], doc_b_id)

    def test_strict_system_prompt_enforces_context_only(self):
        self.assertIn("ONLY", STRICT_SYSTEM_PROMPT)
        self.assertIn("PROVIDED DOCUMENT EXCERPTS", STRICT_SYSTEM_PROMPT)
        self.assertIn("does not contain enough information", STRICT_SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
