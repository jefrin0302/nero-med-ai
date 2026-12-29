# Specialist Clinical Review Rubric (Hepatology, Neurology, Pediatric GI, Lab Medicine)

**Document ID**: `PILOT-REVIEW-RUBRIC-001`  
**Phase**: Phase 6 — US Hospital Pilot (Step 6.1)  
**Target Reviewers**: Board-Certified Hepatologists, Neurologists, Pediatric Gastroenterologists, and Laboratory Medicine / Clinical Genetics Directors  

---

## 1. Reviewer Identification & Threshold Sign-Off Metadata

Each participating specialist completes the following attestation (persisted via `pilot/specialist_feedback.py` to populate `config/clinical_thresholds.yaml`):

- **Reviewer Full Name & Credentials** (e.g., `Dr. Jane Doe, MD, FAASLD`)
- **Subspecialty**: `HEPATOLOGY` | `NEUROLOGY` | `PEDIATRIC_GI` | `LABORATORY_MEDICINE` | `MEDICAL_GENETICS`
- **Institution / Center**
- **Sign-Off Date** (`YYYY-MM-DD`)

---

## 2. Part A — Phase 1 Leipzig 7-Domain Concordance Assessment

For each adjudicated case (`case_id`), evaluate whether NeuroMed AI's automated breakdown matches specialist clinical judgment:

| Evaluation Item | Scoring / Criteria | Pass Standard |
| :--- | :--- | :--- |
| **A1. Tri-State Missingness Integrity** | Unperformed tests (`UNASSESSED`) are never defaulted to normal or `ABSENT`, and `unassessed_domains` lists all missing domains accurately. | Yes / No (`100%` required) |
| **A2. ACMG *ATP7B* Variant Interpretation** | `P`/`LP` alleles score `+1` (monoallelic) or `+4` (biallelic *in trans*), *in-cis* scores `+1` with warning, and `VUS`/`LB`/`B` score `0`. | Yes / No |
| **A3. Hepatic Copper vs. Rhodanine Mutual Exclusivity** | Quantitative copper (`<50 → -1`, `50–250 → +1`, `>250 → +2`) supersedes rhodanine; rhodanine (`+1`) is scored only when quantitative copper is `UNASSESSED`. | Yes / No |
| **A4. Coombs-Negative Hemolytic Anemia & KF Exam Method** | `+1` awarded for Coombs-negative hemolysis regardless of total serum copper; `ABSENT` KF without slit-lamp triggers slit-lamp recommendation warning. | Yes / No |
| **Overall Leipzig Concordance (`leipzig_concordant`)** | Reviewer agrees with `confirmed_leipzig_score` and `diagnostic_category`. | `>= 85%` cohort concordance |

---

## 3. Part B — Phase 2 Clinical Safety & Alert Utility Assessment

| Safety Trigger | Clinical Appropriateness Check |
| :--- | :--- |
| **B1. ALF / New Wilson Index (`>= 11`) / Korman Override** | Correctly escalates acute liver failure or `NWI >= 11` even if statistical ML probability is low (`CRITICAL_EMERGENCY_OVERRIDE`). |
| **B2. Paradoxical Neurological Worsening** | Flags `D_PENICILLAMINE` initiation/escalation in `SEVERE` dystonia or dysarthria/dysphagia (`CRITICAL`) and motor phenotypes (`WARNING`). |
| **B3. Treatment Monitoring (NCC & Urinary Copper)** | Accurately computes `NCC = Serum Cu - 3.15 × Ceruloplasmin`, flags over-depletion (`< 5 µg/dL`), undertreatment (`> 25 µg/dL`), and chelator cytopenia/proteinuria. |
| **B4. Pre-Analytical Specimen Quality** | Flags hemolyzed, lipemic, icteric, non-trace-element-free tube, and incomplete 24h urine samples without corrupting thresholds. |

---

## 4. Part C — Workflow Usability & Alert Fatigue Rating (1–5 Likert Scale)

| Metric | 1 (Poor / Harmful) | 3 (Acceptable) | 5 (Optimal) | Target Mean |
| :--- | :--- | :--- | :--- | :---: |
| **`alert_fatigue_likert`** | Excessive false/redundant alerts causing override fatigue | Moderate noise; manageable | High signal-to-noise; silent on routine non-WD cases | **`>= 4.0`** |
| **`usability_likert`** | Confusing UI, unclear provenance | Usable with minor friction | Clear, transparent, saves chart-review time | **`>= 4.0`** |
| **`clinical_action_would_change`** | Boolean: Would the surfaced Leipzig breakdown or safety alert alter diagnostic workup or prescribing? | Tracked for clinical ROI |
