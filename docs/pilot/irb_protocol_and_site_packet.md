# US Academic Medical Center Pilot Packet & IRB Expedited Protocol

**Document ID**: `PILOT-IRB-PACKET-001`  
**Phase**: Phase 6 — US Hospital Pilot (Step 6.1)  
**System**: NeuroMed AI Clinical Decision Support System (CDSS)  
**Effective Date**: 2026-12-16  
**Regulatory Alignment**: 45 CFR § 46.110 (Category 5), 45 CFR § 164.512(i)(2)(ii) (HIPAA Waiver), FD&C Act § 520(o)(1)(E)

---

## 1. CMIO & Division Chief Executive Brief

- **Clinical Problem**: Wilson disease (WD) affects ~1 in 30,000 individuals, yet median diagnostic delay in US practice exceeds 12–24 months due to heterogeneous hepatic/neuropsychiatric presentations, fragmented copper panels, misinterpretation of *ATP7B* VUS variants, and missed fulminant Acute Liver Failure (ALF) ratios (Korman `ALP/TB < 4.0`, `AST/ALT > 2.2`).
- **Engineering Readiness (Phases 1–5 Complete)**:
  - **Phase 1**: Complete 7-domain EASL-ERN 2025 / AASLD 2022–2023 Leipzig scorer with explicit `PRESENT`/`ABSENT`/`UNASSESSED` tri-state logic and ACMG *ATP7B* variant tiering (`config/clinical_thresholds.yaml`, `clinical_schema.py`).
  - **Phase 2**: Deterministic safety engine for ALF, New Wilson Index (Dhawan `>= 11`), Korman ratios, D-penicillamine paradoxical worsening, NCC/urinary copper maintenance targets, and pre-analytical specimen quality (`clinical_safety.py`).
  - **Phase 3**: Forensic ML audit (`docs/clinical_specs/phase3_ai_validation_audit.md`) and TRIPOD+AI Model Card (`docs/model_card_v4.md`).
  - **Phase 4**: USCDI v3 / HL7 FHIR R4 Bundle mapper, deterministic UCUM unit converter, SMART App Launch v2, and HL7 CDS Hooks 2.0 (`fhir_integration/`).
  - **Phase 5**: HIPAA Security Risk Analysis, AES-256-GCM field encryption + HMAC blind indexing, PHI log redaction, OIDC+PKCE+MFA, and SHA-256 tamper-evident audit ledger (`security/`).
- **Zero-Disruption Pilot Posture**: Deployed initially for **90 days in Silent Shadow Mode (`PILOT_SHADOW_MODE=true`)**, evaluating live EHR FHIR `patient-view` and `order-select` events in the background and returning `{"cards": []}` to the EHR UI so clinical workflows experience **zero** alert interruptions while gathering empirical calibration, concordance, and alert-fatigue telemetry.

---

## 2. Institutional Site Selection Criteria

Target pilot sites are **US Academic Medical Centers / Wilson Disease Centers of Excellence** satisfying:
1. **EHR Interoperability**: Active Epic (App Orchard / FHIR R4 + CDS Hooks 2.0) or Oracle Health (Millennium Ignite FHIR R4) sandbox and production shadow capability.
2. **Clinical Leadership**: Designated Co-Principal Investigators across Adult Hepatology, Movement-Disorder Neurology, and Pediatric Gastroenterology/Hepatology, plus Laboratory Medicine liaison.
3. **Trace-Element Laboratory Standards**: College of American Pathologists (CAP) / CLIA-accredited copper testing using royal-blue trace-element-free tubes, 24h urinary copper, hepatic dry-weight copper (ICP-MS/AAS), and ACMG-tiered *ATP7B* sequencing.
4. **Case Volume**: Minimum 25–40 historical confirmed WD patients (ICD-10-CM `E83.01`) and >= 100 differential mimic charts (MASLD, AIH, PSC, non-WD ALF, essential tremor) over a 5-year lookback.

---

## 3. IRB Expedited Review Protocol (45 CFR § 46.110 Category 5)

### 3.1 Expedited Review Justification
- **Category 5 Eligibility**: Research solely involving clinical data, laboratory records, and diagnostic reports already collected for non-research clinical care (retrospective cohort) plus passive silent-mode decision support telemetry that does not alter patient care (`PILOT_SHADOW_MODE=true`).
- **Risk Classification**: Minimal risk (no investigational therapeutic intervention; no EHR UI display during shadow phase).

### 3.2 HIPAA Waiver of Authorization (45 CFR § 164.512(i)(2)(ii))
1. **Minimal Risk to Privacy**: Inbound patient identifiers are encrypted via AES-256-GCM / HMAC-SHA256 blind indexing (`security/phi_encryption.py`), shadow telemetry stores only salted hashes (`patient_id_hash`), and `PHIRedactionFilter` blocks PHI from logs.
2. **Impracticability**: Retrospective multi-year cohorts include patients lost to follow-up, transferred, or deceased (ALF), making individual authorization impracticable without introducing severe selection bias.
3. **Access & Retention Controls**: RBAC restricted to IRB-approved study staff; shadow logs and de-identified study outputs retained inside the institutional HIPAA enclave under signed BAA.

---

## 4. Retrospective Enriched Cohort Study Design

- **Inclusion (Cases)**: Patients aged `>= 1` year with ICD-10-CM `E83.01` confirmed by 2-specialist chart adjudication (Leipzig `>= 4`, biallelic `P`/`LP` *ATP7B*, or biopsy hepatic copper `> 250 µg/g`).
- **Inclusion (Differential Mimic Controls)**: Enriched non-WD cohort including MASLD/NAFLD, Autoimmune Hepatitis (AIH), Primary Sclerosing Cholangitis (PSC), Acetaminophen/non-WD ALF, Alcohol-Associated Hepatitis, Essential Tremor, Idiopathic Parkinsonism, and heterozygous *ATP7B* carriers.
- **Primary & Secondary Endpoints**:
  1. **Diagnostic Concordance**: Cohen's Kappa ($\kappa$) between NeuroMed AI Leipzig/Safety classification and 2-specialist blinded adjudication (target $\kappa \ge 0.80$).
  2. **Historical Diagnostic Delay**: Median days elapsed between first index abnormal marker (e.g., unexplained ALT/AST, ceruloplasmin `< 20 mg/dL`, movement symptom) and historical clinical diagnosis (`retrospective_study_runner.py`).
  3. **Safety Catch Sensitivity**: 100% capture of ALF (`INR >= 1.5` + encephalopathy), New Wilson Index `>= 11`, Korman dual-positive, and D-penicillamine severe dystonia/dysphagia contraindications.

---

## 5. 90-Day Silent-Mode Shadow Deployment Plan

| Phase | Timeline | Operational Activities | Exit Gate |
| :--- | :---: | :--- | :--- |
| **Stage 1: Integration & Terminology QA** | Days 1–30 | Deploy container in hospital VPC; validate LOINC/UCUM mappings (`unit_converter.py`) against site LIS; verify OIDC+PKCE+MFA and audit chain (`verify_audit_chain()`). | 100% UCUM/LOINC parity on 20 synthetic & de-identified test bundles |
| **Stage 2: Silent Shadow Telemetry** | Days 31–60 | Enable `PILOT_SHADOW_MODE=true` on live `patient-view` and `order-select` hooks (`cds_hooks.py`). Measure alert firing rate, safety catches, and incomplete Leipzig domains (`shadow_telemetry.py`). | Alert firing rate `< 5%` on general hepatology/neurology volume; 0 EHR latency violations (`< 500 ms` p95) |
| **Stage 3: Specialist Adjudication & Sign-Off** | Days 61–90 | Subspecialty leads score 50–100 shadow/retrospective charts using `docs/pilot/specialist_review_rubric.md`; record `SpecialistFeedbackRecord`; sign off `config/clinical_thresholds.yaml`. | Specialist concordance `>= 85%`; Alert Fatigue Likert `>= 4.0/5.0`; CMIO/IRB go/no-go review |
