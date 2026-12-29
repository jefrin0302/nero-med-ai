# BAA & PHI Data-Flow Architecture (HIPAA Safe Harbor & Zero-Data-Retention)

**Document ID**: `COMP-HIPAA-DATAFLOW-001`  
**System**: NeuroMed AI CDSS  
**Effective Date**: 2026-12-16  

---

## 1. PHI Trust Boundary Diagram

```mermaid
flowchart LR
    subgraph EHR["Trusted Hospital / EHR Enclave (BAA Scope)"]
        EHR_UI["Clinician EHR / SMART Launch"]
        FHIR["FHIR R4 / CDS Hooks Gateway (TLS 1.3 + OIDC/MFA)"]
    end

    subgraph APP["NeuroMed AI Trusted Application Enclave (BAA Scope)"]
        AUTH["auth_middleware.py + security/sso_oidc.py (15m Timeout, RBAC, PKCE)"]
        CLIN["clinical_schema.py + clinical_safety.py + Frozen ML Ensemble"]
        ENC["security/phi_encryption.py (AES-256-GCM + HMAC Blind Index)"]
        RED["security/phi_redactor.py (Logging Filter + Safe Harbor Scrubber)"]
        DB[("SQLite / Encrypted DB + SHA-256 Audit Ledger")]
    end

    subgraph EXT["External Services Boundary"]
        LLM["External LLM API (Zero-Data-Retention + BAA)"]
        OBS["Telemetry / Observability (No Raw PHI)"]
    end

    EHR_UI -->|"OIDC + PKCE + MFA"| AUTH
    FHIR -->|"FHIR R4 Bundle (TLS)"| CLIN
    CLIN --> ENC --> DB
    CLIN -->|"Logs"| RED --> OBS
    CLIN -->|"Safe Harbor De-Identified Context Only"| LLM
```

---

## 2. HIPAA Safe Harbor 18-Identifier De-Identification Rules (45 CFR § 164.514(b)(2))

Before any clinical narrative, lab context, or chat query leaves the Trusted Application Enclave to an external LLM API or telemetry sink, **all 18 HIPAA Safe Harbor identifiers MUST be removed or generalized**:

| # | HIPAA Identifier | NeuroMed AI Handling Rule |
| :-: | :--- | :--- |
| 1 | **Names** | Never transmitted to ML (`test_patient_identity_isolation`) or external LLM prompts; scrubbed by `redact_phi_text()`. |
| 2 | **Geographic subdivisions smaller than state** | Coarse `Region` (`North`/`South`/`East`/`West`) only; street, city, county, and ZIP codes prohibited. |
| 3 | **All elements of dates (except year) & ages > 89** | Assessment timestamps stripped from LLM prompts; ages > 89 aggregated to `90+` prior to external export. |
| 4 | **Telephone numbers** | Scrubbed via regex (`[REDACTED-PHONE]`). |
| 5 | **Fax numbers** | Scrubbed via regex (`[REDACTED-PHONE]`). |
| 6 | **Email addresses** | Scrubbed via regex (`[REDACTED-EMAIL]`). |
| 7 | **Social Security numbers** | Scrubbed via regex (`[REDACTED-SSN]`). |
| 8 | **Medical Record Numbers (MRNs)** | Encrypted at rest via AES-256-GCM + HMAC blind index; scrubbed in logs/prompts (`[REDACTED-MRN]`). |
| 9 | **Health plan beneficiary numbers** | Prohibited in clinical inputs; scrubbed if present in unstructured text. |
| 10 | **Account numbers** | Prohibited in clinical inputs; scrubbed if present. |
| 11 | **Certificate / license numbers** | Clinician credentials stored only in local `users`/`audit_logs`; excluded from LLM payloads. |
| 12–13 | **Vehicle / Device identifiers & serial numbers** | Not collected. |
| 14–15 | **Web URLs / IP addresses** | Client IPs stored only in internal `audit_logs`; never forwarded to external LLM prompts. |
| 16–17 | **Biometric identifiers / Full-face photos** | Not collected. |
| 18 | **Any other unique identifying number/code** | Internal sequential `NEUROMED###` IDs stripped from ML inputs (`test_patient_identity_isolation`) and scrubbed (`[REDACTED-MRN]`) in logs/external calls. |

---

## 3. Vendor Business Associate Agreement (BAA) Checklist

| Vendor Category | Mandatory Contractual & Technical Requirements | Sign-Off Gate |
| :--- | :--- | :--- |
| **Cloud Infrastructure Host** (e.g., AWS/GCP/Azure HIPAA-eligible) | Signed BAA; customer-managed KMS keys (CMK) for DB/object storage; private VPC isolation; SOC 2 Type II & ISO 27001 attestation; TLS 1.3 termination. | Required before production PHI |
| **EHR SMART-on-FHIR / CDS Hooks Interface** | Signed EHR developer/customer agreement; OAuth2 PKCE `S256` + TLS mutual auth or signed CDS Hooks JWT (`iss`/`jku`); scoped `patient/*.read` least privilege. | Required before EHR pilot |
| **External LLM Inference Provider** (Gemini / OpenAI) | Signed **BAA** + contractual **Zero-Data-Retention (ZDR)** & **Zero Model Training** guarantees; if unavailable, run local on-prem LLM or restrict strictly to HIPAA Safe Harbor de-identified clinical abstracts. | Required if external LLM enabled |
| **Observability / Tracing** (e.g., LangSmith) | Disabled or self-hosted in BAA VPC for PHI workloads; `PHIRedactionFilter` enforced; `/submit` audit telemetry strictly excludes `patientName`, `patientId`, and raw lab identifiers (`test_submit_audit_logging.py`). | Required before staging/prod |
