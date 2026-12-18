# HIPAA Security Risk Analysis (45 CFR Part 164, Subpart C)

**Document ID**: `COMP-HIPAA-SRA-001`  
**System**: NeuroMed AI Clinical Decision Support System (CDSS)  
**Scope**: US Deployment Architecture (Flask Application, SQLite/Encrypted Persistence, SMART/CDS Hooks API, RAG Knowledge Pipeline)  
**Effective Date**: 2026-12-16  
**Owner**: Healthcare CISO / Security Architecture Lead  

---

## 1. Executive Summary & Scope

This Security Risk Analysis (SRA) evaluates confidentiality, integrity, and availability risks to electronic Protected Health Information (**ePHI**) processed by NeuroMed AI in US healthcare environments under the **HIPAA Security Rule (45 CFR §§ 164.308, 164.310, 164.312)**.

---

## 2. HIPAA Security Rule Safeguards Matrix

### 2.1 Administrative Safeguards (45 CFR § 164.308)

| CFR Citation | Standard | NeuroMed AI Implementation Control | Verification / Owner |
| :--- | :--- | :--- | :--- |
| **§ 164.308(a)(1)** | Security Management Process | Formal SRA (`COMP-HIPAA-SRA-001`), risk register, and least-privilege RBAC (`admin`, `clinician`, `lab_staff`, `technician`). | CISO / Annual Review |
| **§ 164.308(a)(3)** | Workforce Security | Role provisioning via `manage_users.py` or Enterprise OIDC IdP group mapping (`security/sso_oidc.py`); instant deactivation checks on every request in `auth_middleware.py`. | Dept. Head / IAM |
| **§ 164.308(a)(4)** | Information Access Management | Strict role isolation (`@roles_required`); `lab_staff` restricted from patient registry/admin endpoints; Chief Doctor approval gate for RAG guidelines. | `auth_middleware.py` |
| **§ 164.308(a)(5)** | Security Awareness & Training | Mandatory password-change enforcement (`must_change_password`), sliding-window login rate limiting (5 failures / 15 min), and PHI logging prohibitions. | Compliance Officer |
| **§ 164.308(a)(7)** | Contingency Plan | Online crash-consistent database backup via SQLite Backup API (`database.backup_database()`), encrypted off-host snapshots. | Site Reliability / Ops |
| **§ 164.308(b)(1)** | Business Associate Contracts | Executed BAAs required for cloud host, EHR SMART integration, and external LLM/telemetry providers (or Safe Harbor de-identification / ZDR). | Legal / Privacy |

### 2.2 Physical Safeguards (45 CFR § 164.310)

| CFR Citation | Standard | NeuroMed AI Implementation Control |
| :--- | :--- | :--- |
| **§ 164.310(a)(1)** | Facility Access Controls | Production deployment restricted to HIPAA-eligible cloud/hospital data centers with SOC 2 Type II physical access controls. |
| **§ 164.310(b)–(c)** | Workstation Use & Security | Server-enforced **15-minute idle session timeout** (`IDLE_TIMEOUT_SECONDS = 900`), `HttpOnly` + `SameSite=Lax` cookies, and print/PDF controls. |
| **§ 164.310(d)(1)** | Device & Media Controls | Production SQLite/PostgreSQL volumes and backups encrypted at rest; `.gitignore` excludes `*.db`/`*.sqlite` from source control. |

### 2.3 Technical Safeguards (45 CFR § 164.312)

| CFR Citation | Standard | NeuroMed AI Implementation Control | Module Reference |
| :--- | :--- | :--- | :--- |
| **§ 164.312(a)(1)** | Access Control | Unique user IDs, RBAC, 15-min auto-logoff, and field-level **AES-256-GCM** encryption + HMAC-SHA256 blind indexing for PII/PHI (`patient_name`, `mrn`, `dob`). | `security/phi_encryption.py`, `auth_middleware.py` |
| **§ 164.312(b)** | Audit Controls | **Tamper-evident SHA-256 hash-chained `audit_logs`** (`prev_hash` + `entry_hash`) recording auth, access denials, submissions, and governance events. | `security/audit_ledger.py`, `database.py` |
| **§ 164.312(c)(1)** | Integrity | Chain verification (`verify_audit_chain()`), SHA-256 file integrity hashes for RAG documents, and immutable historical assessment snapshots. | `security/audit_ledger.py`, `database.py` |
| **§ 164.312(d)** | Person / Entity Authentication | `scrypt` password hashing for local accounts; Enterprise OIDC + **PKCE (`S256`)** + strict **MFA (`amr` claim)** validation for SSO. | `security/sso_oidc.py`, `database.py` |
| **§ 164.312(e)(1)** | Transmission Security | TLS 1.2+/1.3 in production, `SESSION_COOKIE_SECURE=True`, `Strict-Transport-Security` (HSTS), CSP, `X-Frame-Options`, `X-Content-Type-Options`, and CORS allowlist for FHIR/CDS Hooks. | `app.py` |

---

## 3. Threat Model & Residual Risk Register

| Risk ID | Threat Vector | Likelihood / Impact (Pre-Control) | Implemented Mitigation Control | Residual Risk |
| :--- | :--- | :---: | :--- | :---: |
| **RISK-01** | PHI leakage into application logs or LangSmith telemetry (MRN, SSN, DOB, names) | High / High | `PHIRedactionFilter` attached to root & Flask loggers (`security/phi_redactor.py`); Safe Harbor scrubbing before external LLM/RAG calls. | **Low** |
| **RISK-02** | Unauthorized read of SQLite DB file / backups exposing patient names, MRNs, DOBs | Medium / Critical | Field-level AES-256-GCM encryption + HMAC-SHA256 blind index (`security/phi_encryption.py`) + OS/volume encryption + `.gitignore` exclusion. | **Low** (requires KMS key rotation in prod) |
| **RISK-03** | Silent modification or truncation of `audit_logs` to conceal unauthorized chart access | Medium / High | SHA-256 hash-chained ledger (`prev_hash` + `entry_hash`) + `verify_audit_chain()` integrity check. | **Low** (append-only external SIEM shipping recommended) |
| **RISK-04** | Compromised SSO credentials without second factor | Medium / Critical | OIDC PKCE `S256` + strict `amr` MFA claim verification rejecting single-factor tokens (`security/sso_oidc.py`). | **Low** |
| **RISK-05** | Unattended clinician workstation session hijack | Medium / High | 15-minute idle timeout (`IDLE_TIMEOUT_SECONDS = 900`) + CSRF tokens + `HttpOnly`/`SameSite=Lax`/`Secure` cookies. | **Low** |
| **RISK-06** | Unauthenticated external access to CDS Hooks endpoints (`POST /cds-services/*`) | Medium / Medium | Strict JSON schema validation; production deployment requires mTLS / signed CDS Hooks JWT (`iss`/`jku`) verification + CORS allowlist. | **Medium** (JWT/mTLS gateway enforcement required at EHR edge) |
