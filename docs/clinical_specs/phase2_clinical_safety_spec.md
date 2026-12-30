# Phase 2 Clinical Specification: Clinical Safety, Acute Liver Failure, Neurological Phenotyping & Treatment Monitoring

**Document ID**: `CLIN-SPEC-P2-SAFETY-001`  
**Phase**: Phase 2 — Clinical Safety (Step 2.1)  
**Target System**: NeuroMed AI Clinical Decision Support System (CDSS) — US Deployment Roadmap  
**Status**: Draft for Specialist Clinical Sign-Off  
**Effective Date**: 2026-12-16  
**Authoritative Guideline References**:
1. **EASL-ERN 2025**: European Association for the Study of the Liver. *EASL-ERN Clinical Practice Guidelines on Wilson's disease*. *J Hepatol*. 2025;82(4):690–728 (ALF/Korman ratios & Dhawan/NWI p. 698, Table 9; Treatment monitoring Table 10, p. 712; Paradoxical neurological worsening pp. 705–707).
2. **AASLD 2022/2023**: Schilsky ML, Roberts EA, Bronstein JM, et al. *Practice Guidance on Wilson Disease*. *Hepatology*. 2023;77(4):1428–1455 (New Wilson Index Table 8, p. E60; D-Penicillamine/Trientine/Zinc monitoring pp. E63–E72; Neurological worsening p. E78).
3. **Dhawan et al. (2005)**: Dhawan A, Taylor RM, Cheeseman P, et al. *Wilson's disease in children: 37-year experience and revised King's score for liver transplantation*. *Liver Transpl*. 2005;11(4):441–448.
4. **Korman et al. (2008)**: Korman JD, Volenberg I, Balko J, et al. *Screening for Wilson disease in acute liver failure: A comparison of currently available diagnostic tests*. *Hepatology*. 2008;48(4):1167–1174.

> [!CAUTION]
> **Clinical Safety Boundary**: Phase 2 safety rules operate independently of the calibrated 4-model ML ensemble (whose trained weights remain frozen). Whenever high-acuity clinical safety triggers (such as Acute Liver Failure, New Wilson Index ≥ 11, or Korman fulminant WD criteria) fire, `safe_response_envelope` MUST override any low ML statistical probability and surface urgent specialist escalation.

---

## 1. Acute Liver Failure (ALF), Korman Ratios & New Wilson Index (Dhawan Score)

### 1.1 Acute Liver Failure (ALF) Trigger Criteria
- **Coagulopathy + Encephalopathy Trigger**:
  - `INR >= 1.5` **AND** `hepatic_encephalopathy == PRESENT` -> **`CRITICAL` ALF Alert** (requires immediate hepatology + liver transplant center evaluation).
- **Acute Liver Injury (ALI) / Coagulopathy Pre-Encephalopathy Trigger**:
  - `INR >= 1.5` **AND** `acute_liver_injury == PRESENT` (or severe hyperbilirubinemia / transaminitis without overt encephalopathy) -> **`WARNING` / Escalated Urgent Hepatology Alert** (rapid deterioration to ALF can occur within hours to days in Wilson disease).
- **Low-ML-Risk Safety Override**:
  - If the ML ensemble predicts low probability (`ml_probability < 0.50`) while ALF criteria or `New Wilson Index >= 11` trigger, `safe_response_envelope.override_applied` MUST be set to `True`, elevating the clinical risk banner to `URGENT_CRITICAL_OVERRIDE` and prohibiting routine outpatient discharge guidance.

### 1.2 Korman Biochemical Screening Ratios for Wilsonian ALF
Per Korman et al. (2008), AASLD 2022, and EASL-ERN 2025 (p. 698), standard copper assays (ceruloplasmin, 24h urinary copper) are unreliable or delayed in ALF. Rapidly available liver biochemistries provide high diagnostic discrimination:

| Ratio | Formula | Diagnostic Cutoff | Sensitivity / Specificity | Alert Severity |
| :--- | :--- | :---: | :---: | :--- |
| **ALP / Total Bilirubin** | `ALP (U/L) / Total Bilirubin (mg/dL)` | **`< 4.0`** | ~94% / ~96% | `WARNING` (or `CRITICAL` if combined with `AST/ALT > 2.2` or coagulopathy) |
| **AST / ALT** | `AST (U/L) / ALT (U/L)` | **`> 2.2`** | ~62.5–94% / ~70–87% | `WARNING` (or `CRITICAL` if combined with `ALP/TB < 4.0`) |
| **Dual Korman Pattern** | `ALP/TB < 4.0` **AND** `AST/ALT > 2.2` | Both satisfied | Near-100% specificity in ALF | `CRITICAL` — Urgent Wilsonian ALF workup & transplant evaluation |

*Guard*: Ratio denominators (`Total Bilirubin > 0.0`, `ALT > 0.0`) must be checked to prevent division-by-zero; `ALP/TB < 4.0` is clinically meaningful specifically in the setting of hyperbilirubinemia / acute liver injury (`Total Bilirubin > 1.2 mg/dL` or acute hepatic presentation; if `Total Bilirubin <= 1.2 mg/dL`, `ALP/TB` is reported as informational without firing a false ALF alarm).

### 1.3 New Wilson Index (NWI / Revised King's Wilson Index, Dhawan 2005)
Scored across 5 parameters (0–4 points each; total score **0–20**):

| Parameter | 0 pts | 1 pt | 2 pts | 3 pts | 4 pts |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Total Bilirubin** (`mg/dL`) | `0 – 5.8` | `5.9 – 8.7` | `8.8 – 11.7` | `11.8 – 17.5` | `> 17.5` |
| **INR** | `< 1.30` | `1.30 – 1.69` | `1.70 – 1.99` | `2.00 – 2.49` | `≥ 2.50` |
| **AST** (`U/L`) | `0 – 100` | `101 – 150` | `151 – 200` | `201 – 300` | `> 300` |
| **WBC** (`×10⁹/L` or `×10³/µL`) | `0 – 6.7` | `6.8 – 8.3` | `8.4 – 10.3` | `10.4 – 15.3` | `≥ 15.4` |
| **Serum Albumin** (`g/dL`) | `≥ 4.5` | `3.4 – 4.49` | `2.5 – 3.39` | `2.1 – 2.49` | `≤ 2.09` |

- **Threshold**: **`NWI >= 11`** is a strong predictor of mortality without liver transplantation -> triggers **`CRITICAL`** alert for urgent liver transplant listing / evaluation (even if ML probability is low).
- **Breakpoint Zone (`NWI 9–10`)**: Triggers **`WARNING`** for serial NWI reassessment (every 12–24 hours) and transplant backup preparation.
- **Tri-State Completeness**: If some NWI parameters are `UNASSESSED` (`wbc_count` or `albumin`, etc.), compute `confirmed_nwi_score` from assessed components alongside `unassessed_nwi_parameters` and `[possible_nwi_min, possible_nwi_max]`.

---

## 2. Structured Neurological Phenotype & Paradoxical Worsening Guardrails

### 2.1 UWDRS-Aligned Neurological Phenotype Schema
Replaces flat screening floats with structured tri-state clinical phenotyping (`PRESENT`, `ABSENT`, `UNASSESSED`) plus severity grading (`MILD`, `MODERATE`, `SEVERE`, `UNASSESSED`):
- **Motor Subtypes (UWDRS-aligned)**:
  - `tremor` (resting, postural/wing-beating, intention)
  - `dystonia` (focal, segmental, generalized, oromandibular/risus sardonicus)
  - `parkinsonism` (bradykinesia, rigidity, postural instability)
  - `dysarthria_dysphagia` (bulbar involvement, drooling, speech/swallowing impairment)
  - `ataxia` (gait/limb ataxia, dysmetria)
  - `chorea` (choreoathetosis, involuntary hyperkinesia)
- **Psychiatric Subtypes**:
  - `mood_disorder` (depression, bipolar/mania), `psychosis`, `behavioral_personality_change`, `cognitive_executive_decline`
- **Brain MRI Findings**:
  - `basal_ganglia_t2_hyperintensity` (putamen, caudate, globus pallidus)
  - `midbrain_giant_panda_sign`
  - `thalamic_or_brainstem_lesions` (thalamus, pons, cerebellum)

### 2.2 Paradoxical Neurological Worsening Alert (D-Penicillamine & Rapid Chelation)
Per AASLD 2022 (p. E78) and EASL 2025 (pp. 705–707), initiation or rapid dose escalation of chelating agents—particularly **D-penicillamine** (reported paradoxical worsening in ~10–50% of neurologic WD patients, often irreversible)—mobilizes hepatic copper into circulating NCC/exchangeable plasma copper and can precipitate catastrophic neurological deterioration:
- **Trigger Rules**:
  - **`CRITICAL` Alert**: Patient is on or being considered for `D_PENICILLAMINE` **AND** has severe neurological phenotype (especially `SEVERE` dystonia, `SEVERE` dysarthria/dysphagia, or multi-domain bulbar/motor disability, or active rapid neurological decline). Recommends avoiding aggressive D-penicillamine initiation / considering trientine or zinc monotherapy or ultra-slow titration under specialist neurology + hepatology co-management.
  - **`WARNING` Alert**: Any `PRESENT` motor neurological phenotype (`tremor`, `dystonia`, `parkinsonism`, `dysarthria_dysphagia`, `ataxia`, `chorea`) with `D_PENICILLAMINE` (or `TRIENTINE` initiation) -> flags baseline UWDRS documentation, low-and-slow titration ("start low, go slow"), and close serial neurological monitoring.

---

## 3. Treatment Monitoring Mode & Drug Toxicity Surveillance

### 3.1 Treatment Regimen Modes
Explicit enum `TreatmentRegimen`:
- `UNTREATED` (diagnostic / pre-treatment baseline)
- `D_PENICILLAMINE`
- `TRIENTINE`
- `ZINC`
- `DUAL_CHELATOR_ZINC` (temporary staggered combination for severe hepatic decompensation)
- `UNASSESSED`

### 3.2 Non-Ceruloplasmin-Bound Copper (NCC) Formula & Targets
$$\text{NCC}\ (\mu\text{g/dL}) = \text{Total Serum Copper}\ (\mu\text{g/dL}) - \left(3.15 \times \text{Serum Ceruloplasmin}\ (\text{mg/dL})\right)$$

| Calculated NCC (`µg/dL`) | Clinical Interpretation | Alert Severity |
| :---: | :--- | :--- |
| **`< 0.0`** | Mathematical artifact (assay mismatch / apoceruloplasmin interference); unreliable NCC estimate | `INFO` / `WARNING` (recommend direct exchangeable copper `CuEXC` / `aNCC`) |
| **`0.0 – < 5.0`** (on treatment) | **Copper Over-Depletion / Deficiency Risk** (risk of sideroblastic anemia, neutropenia, myeloneuropathy) | `WARNING` (or `CRITICAL` if accompanied by cytopenias) |
| **`5.0 – 15.0`** | **Target Therapeutic Range** on stable maintenance therapy | `INFO` (On Target) |
| **`> 15.0 – 25.0`** | Borderline elevated NCC; monitor adherence and 24h urinary copper | `WARNING` |
| **`> 25.0`** | **Undertreatment / Non-Adherence / Acute Copper Mobilization** | `WARNING` (or `CRITICAL` if acute liver injury present) |

### 3.3 Regimen-Specific 24-Hour Urinary Copper Maintenance Targets
Per EASL-ERN 2025 Table 10 (p. 712) and AASLD 2022 (pp. E63–E72):

| Regimen | Optimal Maintenance 24h Urine Copper | Over-Treatment / Low Output Flag | Undertreatment / Non-Adherence Flag |
| :--- | :---: | :---: | :---: |
| **D-Penicillamine** | `200 – 500 µg/24h` | `< 200 µg/24h` (and `< 100 µg/24h` strong over-depletion signal; verify adherence vs. over-chelation with NCC) | `> 500 µg/24h` (non-adherence/dietary excess unless early initiation mobilization) |
| **Trientine** | `150 – 500 µg/24h` | `< 150 µg/24h` (potential over-depletion or non-adherence; correlate with NCC) | `> 500 µg/24h` (suboptimal control / non-adherence) |
| **Zinc Salts** | `30 – 75 µg/24h` | `< 30 µg/24h` (copper deficiency / over-treatment risk) | `> 75 µg/24h` (EASL) / `> 100 µg/24h` (AASLD) -> inadequate blockade / non-adherence |

*(Additional Zinc monitoring: `Serum Zinc > 125 µg/dL` confirms adherence/absorption).*

### 3.4 Drug Toxicity Surveillance Alerts
- **Hematologic Cytopenias** (D-penicillamine/trientine marrow suppression or zinc-induced copper-deficiency cytopenia):
  - **Leukopenia / Neutropenia**: `WBC < 3.5 ×10⁹/L` (or `ANC < 1.5 ×10⁹/L`) -> `CRITICAL` if `ANC < 1.0` or `WBC < 2.5`, else `WARNING`.
  - **Thrombocytopenia**: `Platelets < 100 ×10⁹/L` (`CRITICAL` if `< 50 ×10⁹/L`, else `WARNING`; note portal hypertension hypersplenism differential).
  - **Anemia**: `Hemoglobin < 10.0 g/dL` (especially with `NCC < 5.0 µg/dL` on chelation/zinc -> flag copper-deficiency or sideroblastic anemia).
- **Renal / Proteinuria Toxicity** (D-penicillamine immune-complex glomerulonephritis / membranous nephropathy):
  - **Proteinuria**: `24h Urine Protein > 0.3 g/24h` (`300 mg/24h`) or `urine_protein_dipstick >= 1+` -> `WARNING`; **`> 1.0 g/24h`** (`1000 mg/24h`) -> **`CRITICAL`** (nephrotic-range proteinuria; prompt chelator cessation/switch to trientine or zinc).

---

## 4. Pre-Analytical Specimen-Quality Flags

Every sample/panel carries explicit tri-state specimen quality flags (`PRESENT`, `ABSENT`, `UNASSESSED`):
1. **`hemolyzed_sample`**: Releases intracellular RBC copper/AST/LDH, falsely elevating serum copper, AST, and potassium -> invalidates serum copper & AST/ALT Korman ratio reliability (`WARNING`).
2. **`lipemic_sample`**: Interferes with nephelometric ceruloplasmin and spectrophotometric liver enzymes (`WARNING`).
3. **`icteric_sample`**: High bilirubin interferes with colorimetric assays (`INFO`/`WARNING`).
4. **`non_trace_element_free_tube`**: Standard blood/urine collection tubes leach exogenous zinc/copper, causing false-high serum/urinary copper (`WARNING` — repeat in royal-blue trace-element-free tube / acid-washed container).
5. **`incomplete_24h_urine_collection`**: Spot or incomplete `< 24h` collection invalidates basal and maintenance 24h urinary copper thresholds (`WARNING` — verify 24h urine volume and urine creatinine excretion).

---

## 5. Safe Response Envelope (`safe_response_envelope`)

`evaluate_clinical_safety()` returns a unified `ClinicalSafetyResult` containing:
- `alerts`: Ordered list of `SafetyAlert(alert_id, category, severity, title, message, recommended_action, guideline_reference)` (`CRITICAL` -> `WARNING` -> `INFO`).
- `alf_assessment`: `ALFAssessment` (`alf_triggered`, `ali_coagulopathy_triggered`, `korman_alp_tb_ratio`, `korman_alp_tb_positive`, `korman_ast_alt_ratio`, `korman_ast_alt_positive`, `korman_dual_positive`, `new_wilson_index_score`, `new_wilson_index_max_possible`, `new_wilson_index_unassessed`, `urgent_transplant_indicated`).
- `neurological_safety`: `NeurologicalSafetyAssessment` (`phenotype_present`, `severe_bulbar_or_dystonia`, `paradoxical_worsening_risk`).
- `treatment_monitoring_assessment`: `TreatmentMonitoringAssessment` (`regimen`, `ncc_ug_dl`, `ncc_status`, `urinary_copper_target_status`, `toxicity_flags`).
- `specimen_quality_warnings`: List of active pre-analytical specimen quality warnings.
- `safe_response_envelope`: `SafeResponseEnvelope` (`effective_risk_tier`, `ml_probability_raw`, `override_applied`, `override_reason`, `mandatory_escalation_banner`, `prohibited_actions`, `required_clinical_actions`).
