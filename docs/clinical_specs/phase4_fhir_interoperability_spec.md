# Phase 4 Clinical Specification: USCDI v3 / HL7 FHIR R4 Interoperability & CDS Hooks 2.0

**Document ID**: `CLIN-SPEC-P4-FHIR-001`  
**Phase**: Phase 4 — US Healthcare Integration (Step 4.1)  
**Target System**: NeuroMed AI Clinical Decision Support System (CDSS)  
**Standards**: HL7 FHIR R4 (4.0.1), US Core / USCDI v3, UCUM, LOINC, SNOMED CT, RxNorm, SMART App Launch v2, HL7 CDS Hooks 2.0  
**Effective Date**: 2026-12-16  
**Review Status**: `PENDING_CLINICAL_SIGN_OFF`

---

## 1. USCDI v3 / HL7 FHIR R4 Resource Mapping

### 1.1 Inbound EHR Resources → `PatientClinicalSchema`
Every clinical resource absent from the inbound FHIR Bundle MUST remain `ClinicalStatus.UNASSESSED` in `PatientClinicalSchema`—never imputed to normal or `ABSENT`.

| FHIR R4 Resource | USCDI v3 Data Class | Mapped Target in `PatientClinicalSchema` | Mapping & Missingness Rule |
| :--- | :--- | :--- | :--- |
| **`Patient`** | Patient Demographics | `age`, `sex`, `region` (optional) | `birthDate` → age in years (relative to reference/current date); `gender` (`male`→`Male`, `female`→`Female`). Missing fields stay `UNASSESSED`. |
| **`Observation`** (Laboratory) | Laboratory | Copper panel, LFTs, INR, Albumin, WBC, ANC, Platelets, Hb, 24h Urine Protein, Serum/Urinary Zinc, Hepatic Copper | Matched by LOINC code in `config/terminology_mappings.yaml`. `valueQuantity.value` + `valueQuantity.code`/`unit` converted via UCUM converter to canonical US units. `interpretation` / `note` inspected for specimen quality (`HEM`, `LIP`, `ICT`, non-trace tube, incomplete 24h urine). |
| **`Observation`** (Clinical / Ophthalmic / Specimen) | Clinical Observations / Assessment | `kayser_fleischer_rings` (+ `exam_method`), `coombs_negative_hemolytic_anemia`, `rhodanine_stain`, `alcohol_use`, `bmi` | `valueCodeableConcept` / `valueString` / `valueBoolean` mapped to `PRESENT` / `ABSENT` / `UNASSESSED`. Slit-lamp vs. bedside method extracted from `method.coding` or text. |
| **`Observation`** (Genomics) | Genomics / Laboratory | `atp7b_genetics` (`allele_1_tier`, `allele_2_tier`, `phase_status`) | Matched by ATP7B genetic LOINC (`48018-6`, `69548-6`, `55233-1`, `93818-3`) or HGNC `HGNC:779`. ACMG classification (`P`, `LP`, `VUS`, `LB`, `B`) mapped from LOINC answer codes (`LA6668-3`..`LA6675-8`) or text. |
| **`Condition`** | Problems / Health Concerns | `alf_context.hepatic_encephalopathy`, `acute_liver_injury`, `coombs_negative_hemolytic_anemia`, `neurological_phenotype.*`, `family_history` | Matched by SNOMED CT or ICD-10-CM/text. `clinicalStatus` (`active`, `resolved`/`inactive`) determines `PRESENT` vs. `ABSENT`; `verificationStatus = refuted` maps to `ABSENT`. Severity extension/coding (`255604002` mild, `6736007` moderate, `24484000` severe) populates `NeuroSeverity`. |
| **`MedicationStatement` / `MedicationRequest`** | Medications | `treatment_monitoring.regimen`, `initiation_or_escalation_phase` | Active RxNorm codes or medication text map to `D_PENICILLAMINE`, `TRIENTINE`, `ZINC`, or `DUAL_CHELATOR_ZINC`. Absent WD therapies with explicit `UNTREATED` context or no active meds remain `UNASSESSED` (or `UNTREATED` if documented). Draft `MedicationRequest` in `order-select` triggers prospective safety check. |
| **`DiagnosticReport`** | Diagnostic Imaging / Pathology / Genetics | `neuropsychiatric_or_mri`, `hepatic_copper_quantitative`, `rhodanine_stain`, `kayser_fleischer_rings`, `atp7b_genetics` | Parses `conclusionCode` (SNOMED CT) and `conclusion` text plus linked `result` Observations. |

### 1.2 Outbound FHIR R4 Resources (`build_fhir_risk_assessment()`)
- **`RiskAssessment`**:
  - `status`: `"final"`
  - `subject`: `Reference(Patient/<id>)`
  - `prediction`: Probability (`ml_probability` when provided), qualitative risk (`effective_risk_tier`), and rationale summarizing `confirmed_leipzig_score`, `diagnostic_category`, and `unassessed_domains`.
  - `mitigation`: Required clinical actions and prohibited actions from `SafeResponseEnvelope`.
- **`DetectedIssue`** (one resource per `CRITICAL` or `WARNING` `SafetyAlert`):
  - `status`: `"final"`
  - `severity`: `"high"` (`CRITICAL`) or `"moderate"` (`WARNING`)
  - `code`: NeuroMed AI safety alert identifier (`alert_id`) and category
  - `detail`: Clinical alert message + guideline reference
  - `mitigation`: Recommended clinical action

---

## 2. Exact UCUM Unit Conversion Formulas (SI ↔ US Conventional)

All inbound laboratory quantities are normalized deterministically to the canonical US units used in `config/clinical_thresholds.yaml`:

| Analyte | Canonical US Unit | Accepted SI / Variant UCUM Units | Exact Conversion Formula (to Canonical US Unit) |
| :--- | :---: | :--- | :--- |
| **Serum Ceruloplasmin** | `mg/dL` | `g/L`, `mg/L`, `ug/mL` | `g/L × 100.0` (e.g., `0.08 g/L → 8.0 mg/dL`); `mg/L × 0.1` |
| **Total / Free Serum Copper** | `ug/dL` (`mcg/dL`) | `umol/L`, `mg/L`, `ug/L` | `umol/L × 6.3546` (Cu atomic mass `63.546 g/mol`); `mg/L × 100.0`; `ug/L × 0.1` |
| **24h Urinary Copper** | `ug/24h` (`mcg/24h`) | `umol/24h`, `umol/d`, `mg/24h`, `mg/d` | `umol/24h × 63.546` (e.g., `2.5 umol/24h → 158.87 mcg/24h`); `mg/24h × 1000.0` |
| **Quantitative Hepatic Copper** | `ug/g` (`mcg/g`) | `umol/g`, `mg/kg`, `mg/g`, `ppm` | `umol/g × 63.546` (e.g., `4.5 umol/g → 285.96 mcg/g`); `mg/kg × 1.0`; `mg/g × 1000.0` |
| **Total Bilirubin** | `mg/dL` | `umol/L` | `umol/L / 17.104` (e.g., `171.04 umol/L → 10.0 mg/dL`) |
| **Serum Albumin** | `g/dL` | `g/L`, `mg/dL` | `g/L × 0.1` (e.g., `35.0 g/L → 3.5 g/dL`); `mg/dL × 0.001` |
| **Hemoglobin** | `g/dL` | `g/L`, `mmol/L` | `g/L × 0.1`; `mmol/L × 1.6114` |
| **WBC / ANC / Platelets** | `10*3/uL` | `10*9/L`, `/uL`, `/mm3`, `10*12/L` | `10*9/L × 1.0`; `/uL × 0.001`; `10*12/L × 1000.0` |
| **24h Urine Protein** | `g/24h` | `mg/24h`, `mg/d` | `mg/24h × 0.001` |
| **Serum Zinc** | `ug/dL` (`mcg/dL`) | `umol/L`, `mg/L` | `umol/L × 6.538` (Zn `65.38 g/mol`); `mg/L × 100.0` |
| **ALT, AST, ALP, GGT** | `U/L` | `[iU]/L`, `IU/L`, `ukat/L` | `IU/L × 1.0`; `ukat/L × 60.0` |

*Error Handling*: Unrecognized or dimensionally incompatible UCUM units raise `UnsupportedUnitError` rather than silently passing unscaled numbers into clinical thresholds.

---

## 3. Core LOINC, SNOMED CT & RxNorm Terminology Summary

All mappings are externalized in `config/terminology_mappings.yaml`:
- **LOINC**: Ceruloplasmin (`2064-4`, `13965-9`, `51487-7`), Serum Copper (`5631-7`, `14672-0`), Free Copper (`48349-5`, `74425-0`), 24h Urinary Copper (`5633-3`, `14673-8`, `21233-2`), Hepatic Copper (`17865-7`, `5632-5`), ALT (`1742-6`, `1743-4`), AST (`1920-8`, `30239-8`), Total Bilirubin (`1975-2`), Albumin (`1751-7`, `61151-7`), ALP (`6768-6`), INR (`6301-6`, `34714-6`), GGT (`2324-2`), WBC (`6690-2`), ANC (`751-8`), Platelets (`777-3`), Hemoglobin (`718-7`), 24h Urine Protein (`2889-4`), ATP7B Genetics (`48018-6`, `69548-6`, `55233-1`).
- **SNOMED CT**: Wilson disease (`88518009`), KF rings (`75148009`), Hepatic encephalopathy (`13920009`), ALF (`59927004`), Hemolytic anemia (`61261009`), Tremor (`26079004`), Dystonia (`15802004`), Parkinsonism (`32798002`), Dysarthria (`8011004`), Dysphagia (`40739000`), Ataxia (`20262006`), Chorea (`271700006`).
- **RxNorm**: D-Penicillamine (`7980`, `203566`, `198081`), Trientine (`38685`, `336735`, `2053151`), Zinc (`11430`, `11428`, `105396`, `313734`).

---

## 4. SMART on FHIR Scopes & CDS Hooks Alert Governance

### 4.1 SMART App Launch v2 (`/.well-known/smart-configuration`)
- **Supported Scopes**: `launch`, `launch/patient`, `openid`, `fhirUser`, `offline_access`, `patient/Patient.read`, `patient/Observation.read`, `patient/Condition.read`, `patient/MedicationStatement.read`, `patient/DiagnosticReport.read`, `patient/RiskAssessment.write`.
- **Capabilities**: `launch-ehr`, `launch-standalone`, `client-public`, `client-confidential-symmetric`, `context-ehr-patient`, `permission-patient`, `sso-openid-connect`.

### 4.2 CDS Hooks 2.0 Alert-Fatigue Suppression Policy
- **`patient-view` (`POST /cds-services/neuromed-patient-view`)**:
  - **Emit `critical` card**: When `CRITICAL` safety alerts fire (ALF, New Wilson Index `>= 11`, Korman dual-positive, critical toxicity, critical paradoxical worsening).
  - **Emit `warning` card**: When `WARNING` safety alerts fire or `confirmed_leipzig_score >= 4` without an overriding critical card.
  - **Emit `info` card**: When `2 <= confirmed_leipzig_score <= 3` (probable WD requiring completion of `unassessed_domains`).
  - **Suppress (`{"cards": []}`)**: When `confirmed_leipzig_score <= 1` AND zero `CRITICAL`/`WARNING` safety alerts fire. Healthy or routine non-WD patients receive **zero** intrusive pop-ups.
- **`order-select` (`POST /cds-services/neuromed-order-select`)**:
  - Inspects `context.draftOrders` for Wilson pharmacotherapies (`D-penicillamine`, `trientine`, `zinc`).
  - **Emit `critical` / `warning` card**: When drafting D-penicillamine (or rapid trientine initiation) in a patient with `PRESENT` motor phenotypes—especially `SEVERE` dystonia or dysarthria/dysphagia—or active renal/hematologic contraindications (`proteinuria > 0.3 g/24h`, `ANC < 1.5`, `platelets < 100`).
  - **Suppress (`{"cards": []}`)**: When no drug-phenotype or toxicity conflict exists.
