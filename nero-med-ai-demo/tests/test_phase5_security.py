"""
tests/test_phase5_security.py

Comprehensive Security & Compliance Test Suite for Phase 5 Step 5.1:
1. AES-256-GCM field-level PHI encryption round-trip and HMAC-SHA256 blind-index MRN lookup.
2. PHI redaction logging filter stripping MRNs, emails, SSNs, DOBs, and names.
3. OIDC SSO token validation: PKCE S256, strict MFA (`amr`) enforcement, and IdP group-to-RBAC mapping.
4. Tamper-evident SHA-256 hash-chained audit ledger verification & tamper detection.
5. 15-minute HIPAA idle session timeout enforcement, security headers (CSP, HSTS, X-Frame-Options,
   X-Content-Type-Options), and configurable CORS allowlist for FHIR/CDS Hooks.
"""

import logging
import os
import sqlite3
import tempfile
import time
import unittest

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.asymmetric import rsa

from app import app
from database import create_user, init_db, log_audit_event, open_db, verify_audit_log_integrity
from security import (
    OIDCAuthenticationError,
    PHIRedactionFilter,
    compute_mrn_blind_index,
    create_signed_jwt,
    decrypt_phi,
    encrypt_phi,
    generate_pkce_pair,
    redact_phi_text,
    validate_oidc_id_token,
    verify_pkce_challenge,
)


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(self.format(record))


class TestPhase5SecurityAndCompliance(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test_phase5_security.db")
        init_db(self.db_path)

        self.orig_db = app.config.get("DB_PATH")
        self.orig_testing = app.config.get("TESTING")
        self.orig_csrf = app.config.get("WTF_CSRF_ENABLED")
        self.orig_cors = app.config.get("CORS_ALLOWED_ORIGINS")

        app.config["DB_PATH"] = self.db_path
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        self.client = app.test_client()

    def tearDown(self):
        app.config["DB_PATH"] = self.orig_db
        app.config["TESTING"] = self.orig_testing
        app.config["WTF_CSRF_ENABLED"] = self.orig_csrf
        app.config["CORS_ALLOWED_ORIGINS"] = self.orig_cors
        self.temp_dir.cleanup()

    def test_aes_256_gcm_phi_encryption_and_hmac_blind_index(self):
        key = os.urandom(32)
        hmac_key = os.urandom(32)

        enc_name = encrypt_phi("Eleanor Vance", key=key)
        enc_mrn = encrypt_phi("MRN-994812", key=key)
        enc_dob = encrypt_phi("1994-07-19", key=key)

        self.assertTrue(enc_name.startswith("enc:v1:"))
        self.assertNotIn("Eleanor", enc_name)
        self.assertNotIn("994812", enc_mrn)

        # Round-trip decryption
        self.assertEqual(decrypt_phi(enc_name, key=key), "Eleanor Vance")
        self.assertEqual(decrypt_phi(enc_mrn, key=key), "MRN-994812")
        self.assertEqual(decrypt_phi(enc_dob, key=key), "1994-07-19")

        # Wrong key fails authentication tag
        wrong_key = os.urandom(32)
        with self.assertRaises(InvalidTag):
            decrypt_phi(enc_mrn, key=wrong_key)

        # Deterministic HMAC blind index across case/whitespace & SQLite lookup
        idx_1 = compute_mrn_blind_index("mrn-994812", hmac_key=hmac_key)
        idx_2 = compute_mrn_blind_index(" MRN-994812 ", hmac_key=hmac_key)
        self.assertEqual(idx_1, idx_2)
        self.assertEqual(len(idx_1), 64)

        with open_db(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO patients (patient_id, patient_name, patient_name_enc, mrn_enc, mrn_blind_idx, dob_enc)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                ("NEUROMED001", "[ENCRYPTED]", enc_name, enc_mrn, idx_1, enc_dob),
            )
            conn.commit()
            row = conn.execute(
                "SELECT patient_name_enc, mrn_enc FROM patients WHERE mrn_blind_idx = ?;",
                (compute_mrn_blind_index("MRN-994812", hmac_key=hmac_key),),
            ).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(decrypt_phi(row["patient_name_enc"], key=key), "Eleanor Vance")
            self.assertEqual(decrypt_phi(row["mrn_enc"], key=key), "MRN-994812")

    def test_phi_redaction_logging_filter(self):
        test_logger = logging.getLogger("phase5_phi_test_logger")
        test_logger.setLevel(logging.INFO)
        test_logger.propagate = False
        handler = _ListHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        test_logger.handlers = [handler]
        test_logger.filters = [PHIRedactionFilter()]

        test_logger.info(
            "Loaded patient_name=Alice Vance, MRN: 882741, SSN 123-45-6789, email alice.vance@hospital.org, DOB: 1988-03-14"
        )
        test_logger.info("Secondary check for %s and %s", "NEUROMED042", "bob@clinic.com")

        self.assertEqual(len(handler.messages), 2)
        combined = "\n".join(handler.messages)
        for sensitive in ("Alice Vance", "882741", "123-45-6789", "alice.vance@hospital.org", "1988-03-14", "NEUROMED042", "bob@clinic.com"):
            self.assertNotIn(sensitive, combined)
        self.assertIn("[REDACTED-SSN]", combined)
        self.assertIn("[REDACTED-MRN]", combined)
        self.assertIn("[REDACTED-EMAIL]", combined)
        self.assertIn("[REDACTED-DOB]", combined)
        self.assertIn("[REDACTED-NAME]", combined)

    def test_oidc_sso_pkce_mfa_and_rbac_mapping(self):
        verifier, challenge = generate_pkce_pair()
        self.assertTrue(verify_pkce_challenge(verifier, challenge))
        self.assertFalse(verify_pkce_challenge("wrong-verifier", challenge))

        secret = "oidc-test-hs256-secret-key"
        now = int(time.time())

        # 1. Valid HS256 token with MFA -> maps neuromed-clinicians -> clinician
        valid_claims = {
            "iss": "https://idp.hospital.org",
            "aud": "neuromed-ai-us",
            "sub": "user-123",
            "preferred_username": "dr.smith",
            "name": "Dr. Jane Smith",
            "email": "jsmith@hospital.org",
            "exp": now + 600,
            "amr": ["pwd", "mfa"],
            "groups": ["neuromed-clinicians"],
        }
        tok = create_signed_jwt(valid_claims, secret, algorithm="HS256")
        user_info = validate_oidc_id_token(
            tok,
            issuer="https://idp.hospital.org",
            audience="neuromed-ai-us",
            verification_key=secret,
        )
        self.assertEqual(user_info["role"], "clinician")
        self.assertIn("mfa", user_info["amr"])

        # 2. RS256 token mapping admin group
        priv_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pub_key = priv_key.public_key()
        admin_claims = dict(valid_claims, groups=["neuromed-admins"], amr=["hwk"])
        rs_tok = create_signed_jwt(admin_claims, priv_key, algorithm="RS256")
        admin_info = validate_oidc_id_token(
            rs_tok,
            issuer="https://idp.hospital.org",
            audience="neuromed-ai-us",
            verification_key=pub_key,
        )
        self.assertEqual(admin_info["role"], "admin")

        # 3. Missing MFA (`amr` lacks MFA method) -> rejected
        no_mfa_claims = dict(valid_claims, amr=["pwd"])
        no_mfa_tok = create_signed_jwt(no_mfa_claims, secret, algorithm="HS256")
        with self.assertRaises(OIDCAuthenticationError):
            validate_oidc_id_token(
                no_mfa_tok,
                issuer="https://idp.hospital.org",
                audience="neuromed-ai-us",
                verification_key=secret,
            )

        # 4. Unmapped IdP group -> rejected
        bad_group_claims = dict(valid_claims, groups=["external-guests"])
        bad_group_tok = create_signed_jwt(bad_group_claims, secret, algorithm="HS256")
        with self.assertRaises(OIDCAuthenticationError):
            validate_oidc_id_token(
                bad_group_tok,
                issuer="https://idp.hospital.org",
                audience="neuromed-ai-us",
                verification_key=secret,
            )

    def test_tamper_evident_audit_log_chain_and_detection(self):
        id1 = log_audit_event("LOGIN_SUCCESS", status="SUCCESS", username="dr_a", details="Signed in", db_path=self.db_path)
        id2 = log_audit_event("ASSESSMENT_SUBMIT", status="SUCCESS", username="dr_a", resource_id="NEUROMED001", details="Patient SSN 123-45-6789", db_path=self.db_path)
        id3 = log_audit_event("LOGOUT", status="SUCCESS", username="dr_a", details="Signed out", db_path=self.db_path)
        self.assertGreater(id1, 0)
        self.assertGreater(id3, id2)

        # Verify PHI scrubbed from audit details
        with open_db(self.db_path) as conn:
            row2 = conn.execute("SELECT details FROM audit_logs WHERE log_id = ?;", (id2,)).fetchone()
            self.assertNotIn("123-45-6789", row2["details"])
            self.assertIn("[REDACTED-SSN]", row2["details"])

        # Valid chain passes
        valid_res = verify_audit_log_integrity(self.db_path)
        self.assertTrue(valid_res["valid"])
        self.assertEqual(valid_res["checked_entries"], 3)

        # Tamper with row 2 in SQLite directly
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("UPDATE audit_logs SET action = 'TAMPERED_ACTION' WHERE log_id = ?;", (id2,))
            conn.commit()
        finally:
            conn.close()

        broken_res = verify_audit_log_integrity(self.db_path)
        self.assertFalse(broken_res["valid"])
        self.assertEqual(broken_res["broken_log_id"], id2)

    def test_15min_idle_session_timeout_and_security_headers(self):
        user = create_user("hipaa_doc", "ClinicianPass123!", "Dr. HIPAA", "clinician", db_path=self.db_path)

        # 1. Active session (< 15 min) succeeds & includes Phase 5 security headers
        with self.client.session_transaction() as sess:
            sess["user_id"] = user["user_id"]
            sess["username"] = user["username"]
            sess["role"] = user["role"]
            sess["full_name"] = user["full_name"]
            sess["last_active"] = time.time() - 60  # 1 minute ago

        res_ok = self.client.get("/about")
        self.assertEqual(res_ok.status_code, 200)
        self.assertIn("default-src 'self'", res_ok.headers.get("Content-Security-Policy", ""))
        self.assertIn("max-age=31536000", res_ok.headers.get("Strict-Transport-Security", ""))
        self.assertEqual(res_ok.headers.get("X-Frame-Options"), "SAMEORIGIN")
        self.assertEqual(res_ok.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertTrue(app.config.get("SESSION_COOKIE_HTTPONLY"))
        self.assertEqual(app.config.get("SESSION_COOKIE_SAMESITE"), "Lax")

        # 2. Idle session > 15 minutes (905s > 900s) is invalidated
        with self.client.session_transaction() as sess:
            sess["user_id"] = user["user_id"]
            sess["username"] = user["username"]
            sess["role"] = user["role"]
            sess["full_name"] = user["full_name"]
            sess["last_active"] = time.time() - 905

        res_expired = self.client.get("/about")
        self.assertEqual(res_expired.status_code, 302)
        self.assertIn("/login", res_expired.headers.get("Location", ""))

        # 3. Configurable CORS allowlist on CDS Hooks
        app.config["CORS_ALLOWED_ORIGINS"] = ["https://ehr.hospital.org"]
        res_cors_ok = self.client.get("/cds-services", headers={"Origin": "https://ehr.hospital.org"})
        self.assertEqual(res_cors_ok.headers.get("Access-Control-Allow-Origin"), "https://ehr.hospital.org")

        res_cors_bad = self.client.get("/cds-services", headers={"Origin": "https://evil.example.com"})
        self.assertIsNone(res_cors_bad.headers.get("Access-Control-Allow-Origin"))


if __name__ == "__main__":
    unittest.main()
