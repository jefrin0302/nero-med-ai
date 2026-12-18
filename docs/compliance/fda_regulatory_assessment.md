# FDA Digital Health Regulatory Assessment (21st Century Cures Act § 3060 / FD&C Act § 520(o)(1)(E))

**Document ID**: `COMP-FDA-REG-001`  
**System**: NeuroMed AI Clinical Decision Support System (CDSS)  
**Regulatory Frameworks**:
- 21st Century Cures Act Section 3060(a) — FD&C Act § 520(o)(1)(E)
- FDA Final Guidance: *Clinical Decision Support Software* (September 28, 2022)
- 21 CFR Part 820 (QMSR) / IEC 62304 / ISO 14971 / FDA GMLP

---

## 1. Evaluation Against the 4 Non-Device CDS Statutory Criteria

Under **FD&C Act § 520(o)(1)(E)**, a software function is excluded from the FDA definition of a medical device (Non-Device CDS) **only if it meets ALL FOUR criteria**:

| Criterion | Statutory Requirement | NeuroMed AI Assessment | Status |
| :---: | :--- | :--- | :---: |
| **1** | Not intended to acquire, process, or analyze a medical image or signal from an IVD or pattern/signal from a signal acquisition system. | Operates on structured EHR lab values, clinician-entered phenotypes, and text reports (`DiagnosticReport` conclusions)—not raw DICOM pixel arrays, EEG waveforms, or raw NGS FASTQ/BAM files. | **PASS** *(Boundary: must not ingest raw MRI pixels directly)* |
| **2** | Intended for displaying, analyzing, or printing medical information about a patient or other medical information (e.g., clinical guidelines). | Displays structured patient labs, EASL/AASLD 2022–2025 clinical guidelines, and retrieved RAG citations. | **PASS** |
| **3** | Intended for supporting or providing recommendations to a health care professional (HCP) about prevention, diagnosis, or treatment. | Strictly RBAC-gated to authenticated HCPs (`admin`, `clinician`, `lab_staff`); not direct-to-patient diagnostic software. | **PASS** |
| **4** | **Intended to enable the HCP to independently review the basis for such recommendations** so that it is not the intent that the HCP rely primarily on the software to make a clinical diagnosis or treatment decision. | **Split Assessment** across NeuroMed AI's three functional layers (see Section 2). | **CONDITIONAL / SPLIT** |

---

## 2. Regulatory Impact of ML Stacking Score & Phase 2 ALF Time-Critical Alerts

### 2.1 Deterministic 7-Domain Leipzig Scorer (`clinical_schema.py`)
- **Criterion 4 Alignment**: **Strong**. Every point (`-1` to `+15`) is computed deterministically from transparent externalized thresholds (`config/clinical_thresholds.yaml`) with explicit citation to EASL-ERN 2025 Table 6 and AASLD 2022 Table 7, plus explicit `unassessed_domains` so the clinician can independently verify every criterion.

### 2.2 Calibrated 4-Model ML Stacking Probability (`wilson_artifacts/`)
- **FDA Risk**: Under the September 2022 FDA CDS Guidance, software that outputs a **numerical probability/risk score of a specific disease** (`"88.4% Wilson Disease Risk"`) from a complex multi-model ensemble (XGBoost + RF + RBF-SVM + LogReg + Isotonic Calibrator) is generally interpreted by FDA as **Device Software (SaMD)** because an HCP cannot independently reconstruct the mathematical decision boundary—even with post-hoc SHAP approximations—and the output drives diagnostic likelihood.

### 2.3 Phase 2 ALF Time-Critical Alerts & Safety Overrides (`clinical_safety.py`)
- **FDA Risk**: FDA's 2022 CDS Guidance explicitly identifies **time-critical clinical decision-making** (acute/emergent conditions where delayed or inaccurate action leads to severe harm, such as Acute Liver Failure, New Wilson Index `>= 11` urgent liver transplant listing, and `CRITICAL_EMERGENCY_OVERRIDE`) as **Device / Class II SaMD** rather than Non-Device CDS, because urgency restricts independent manual verification.

---

## 3. Product-Labeling, UX, and Regulatory Pathway Requirements

| Pathway | Product Scope & Allowed Features | Mandatory Labeling & UX Guardrails | Regulatory Submission |
| :--- | :--- | :--- | :--- |
| **Pathway A: Non-Device CDS** *(Informational / Guideline Reference Only)* | • Transparent 7-domain Leipzig checklist calculator with explicit citations.<br>• Guideline-grounded RAG Q&A (`medical_docs/`).<br>• Remove/suppress calibrated ML diagnostic risk percentages, binary disease labels (`"High Predicted Risk"`), and autonomous ALF/transplant emergency triage overrides. | • Display full formula & guideline citation beside every calculated number.<br>• Explicitly label: *"Informational Guideline Reference — Not for primary diagnosis or urgent triage."* | **Exempt** under FD&C Act § 520(o)(1)(E) *(recommended FDA Pre-Submission Q-Sub to confirm)* |
| **Pathway B: Class II SaMD** *(Full NeuroMed AI ML + ALF Safety Suite)* | • Full 4-model calibrated ML probability + SHAP.<br>• Phase 2 ALF, Korman, New Wilson Index `>= 11` urgent transplant alerts, and D-penicillamine paradoxical worsening CDS Hooks overrides. | • Design Controls (**21 CFR 820 / ISO 13485**), IEC 62304 Class B/C lifecycle, ISO 14971 risk management, TRIPOD+AI clinical validation on real-world multi-center US cohorts, Predetermined Change Control Plan (PCCP) for ML updates.<br>• Prominent FDA-cleared Intended Use statement & contraindications (`docs/model_card_v4.md`). | **FDA 510(k)** (if predicate exists) or **De Novo** classification |

**Current Deployment Determination**: While the v4 ML ensemble remains trained on synthetic data (`docs/clinical_specs/phase3_ai_validation_audit.md`), NeuroMed AI **cannot** be marketed in the US as a Class II SaMD without multi-center retrospective/prospective US clinical validation and FDA clearance/authorization.
