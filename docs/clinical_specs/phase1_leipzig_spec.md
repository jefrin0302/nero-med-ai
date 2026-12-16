# Phase 1 Clinical Specification: Complete 7-Domain EASL/AASLD Leipzig Scoring & Tri-State Patient Schema

**Document ID**: `CLIN-SPEC-P1-LEIPZIG-001`  
**Phase**: Phase 1 — Clinical Completeness (Step 1.1)  
**Target System**: NeuroMed AI Clinical Decision Support System (CDSS) — US Deployment Roadmap  
**Status**: Draft for Specialist Clinical Sign-Off  
**Effective Date**: 2026-12-16  
**Authoritative Guideline References**:
1. **EASL-ERN 2025**: European Association for the Study of the Liver. *EASL-ERN Clinical Practice Guidelines on Wilson's disease*. *J Hepatol*. 2025;82(4):690–728 (Table 6, p. 696; Genetic testing, p. 700; Histochemistry/Biopsy, pp. 698–700).
2. **AASLD 2022/2023**: Schilsky ML, Roberts EA, Bronstein JM, et al. *A multidisciplinary approach to the diagnosis and management of Wilson disease: Executive summary of the 2022 Practice Guidance on Wilson disease from the American Association for the Study of Liver Diseases*. *Hepatology*. 2023;77(4):1428–1455 (and full Practice Guidance Table 7, p. E60).
3. **Ferenci Consensus (2003)**: Ferenci P, Caca K, Loudianos G, et al. *Diagnosis and phenotypic classification of Wilson disease* (8th International Meeting on Wilson Disease, Leipzig). *Liver Int*. 2003;23(3):139–142.
4. **ACMG/AMP 2015**: Richards S, Aziz N, Bale S, et al. *Standards and guidelines for the interpretation of sequence variants*. *Genet Med*. 2015;17(5):405–424.

> [!CAUTION]
> **Clinical Decision Support Boundary**: All cutoffs and scoring rules in this specification are externalized in `config/clinical_thresholds.yaml` and require formal specialist sign-off (`reviewed_by`, `guideline_reference`, `effective_date`) prior to clinical deployment. NeuroMed AI provides informational decision support and does not replace specialist hepatology, neurology, ophthalmology, or medical genetics judgment.

---

## 1. Purpose & Gap Remediation Summary

A pre-Phase 1 audit of NeuroMed AI identified five clinical-completeness defects in the legacy Leipzig implementation (`clinical_evaluation.py`, `rag_system.py`, `templates/about.html`):

1. **Incomplete Domain Coverage (4 of 7 Domains)**: Only Kayser-Fleischer rings, serum ceruloplasmin, 24h urinary copper, and `ATB7B Gene Mutation` were scored; hepatic parenchymal copper (quantitative dry-weight vs. rhodanine stain), Coombs-negative hemolytic anemia, and formal neuropsychiatric/brain MRI findings were hardcoded as unassessed.
2. **Silent Missing-to-Normal Coercion**: `calculate_patient_leipzig_breakdown()` in `clinical_evaluation.py` silently coerced `None` inputs to normal defaults (e.g., `Ceruloplasmin Level -> 30.0 mg/dL`, `Copper in Urine -> 20.0 µg/24h`, `Kayser-Fleischer Rings -> 0`, `ATB7B Gene Mutation -> 0`), conflating *untested* (`UNASSESSED`) with *tested negative* (`ABSENT`).
3. **Binary Genetic Simplification**: Legacy `ATB7B Gene Mutation` (`0`/`1`) awarded `+2` points regardless of zygosity or ACMG variant pathogenicity, violating the Leipzig standard (`+4` for 2 disease-causing alleles, `+1` for 1 disease-causing allele, `0` for `VUS`/`LB`/`B`).
4. **Frontend/Backend Scoring Divergence**: `templates/about.html` awarded `+1`/`+2` Leipzig points from the raw `Neurological Symptoms Score` slider, whereas `clinical_evaluation.py` and `rag_system.py` assigned `0` points without specialist neurological/MRI confirmation.
5. **Hardcoded & Divergent Reference Ranges**: Biochemical thresholds were duplicated across `clinical_evaluation.py`, `database.py` (`BIOMARKER_SPECS`), `lab_import.py`, and `rag_system.py` with minor boundary discrepancies (e.g., ALT ULN `40.0` vs. `56.0 U/L`; INR `0.8–1.2` vs. `0.8–1.1`; ALP `40–130` vs. `44–147 U/L`).

This specification defines the canonical Phase 1 rules to eliminate all five defects while preserving ML ensemble weights untouched.

---

## 2. Tri-State Missingness Logic (`PRESENT`, `ABSENT`, `UNASSESSED`)

Every clinical variable in the core Pydantic patient schema MUST carry an explicit `ClinicalStatus` enumeration rather than relying on `bool` or nullable `Optional` primitives whose `None` or `False` meaning is ambiguous:

| State | Enum Value | Clinical Semantics | Leipzig Point Behavior | Inclusion in `unassessed_domains` |
| :--- | :--- | :--- | :--- | :--- |
| **Present** | `PRESENT` | Investigation/exam was performed and the abnormal finding or measured clinical observation is present/documented. | Scored strictly according to domain value/tier rules. | **No** (Assessed) |
| **Absent** | `ABSENT` | Investigation/exam was performed and the finding was explicitly absent/negative, or the quantitative lab measurement falls within the non-scoring normal range. | `0` points (except quantitative hepatic copper `< 50 µg/g` dry weight, which scores `-1` point). | **No** (Assessed) |
| **Unassessed** | `UNASSESSED` | Investigation/exam was not performed, pending, indeterminate, or missing from the clinical record. | Strictly `0` points added to `confirmed_leipzig_score`. Never imputed or coerced to normal/`ABSENT`. | **Yes** (Added to `unassessed_domains`) |

### 2.1 Tri-State Invariants
1. **No Silent Zero/Normal Fabrication**: A missing numeric lab (e.g., `Ceruloplasmin Level = None` or `NaN`) MUST deserialize to `status = ClinicalStatus.UNASSESSED` with `value = None`, NEVER `30.0 mg/dL` or `0.0`.
2. **Legacy Input Adapter Rules**:
   - When ingesting legacy payloads (e.g., `0`/`1`, `"Yes"`/`"No"`, `True`/`False`), `1`/`"Yes"`/`True` maps to `PRESENT`, `0`/`"No"`/`False` maps to `ABSENT`, and `None`/`""`/`"N/A"`/`NaN` maps to `UNASSESSED`.
   - For numeric biomarkers, any valid numeric measurement within physiological bounds sets `status` based on the domain cutoff (`PRESENT` if abnormal/scoring or recorded positive finding; for continuous variables in the patient schema, an explicit `status` of `PRESENT` denotes a valid measured observation, `ABSENT` denotes explicitly documented normal/negative test when numeric value is omitted or within normal bounds, and `UNASSESSED` denotes not tested). Specifically, in the Pydantic variable wrapper:
     - **Quantitative variables (`QuantitativeClinicalVariable`)**: If `value is not None` and `status` is not `UNASSESSED`, the measurement is assessed (`PRESENT` if clinically abnormal/positive or `ABSENT` if normal/negative — or explicitly tagged `ASSESSED` via `PRESENT`/`ABSENT` per threshold evaluation). If `value is None` and `status == UNASSESSED`, the domain is unassessed. To enforce uniform tri-state semantics across every variable:
       - `PRESENT`: Test performed and finding/abnormality is present (or quantitative test performed with abnormal/scoring result; for demographic/vital measures like `Age` or `BMI`, `PRESENT` means measured/recorded).
       - `ABSENT`: Test performed and finding is absent/within normal limits (e.g., normal ceruloplasmin `>= 20 mg/dL`, negative KF rings, no psychiatric symptoms).
       - `UNASSESSED`: Test/attribute not performed, not evaluated, or missing.
3. **Confirmed Score vs. Unassessed Domains**:
   - `confirmed_leipzig_score`: Exact sum of points from domains whose status is `PRESENT` or `ABSENT` (range: `-1` to `+15`).
   - `unassessed_domains`: Ordered list of all of the 7 Leipzig domains that are `UNASSESSED` (cannot be ruled out without completing them).
   - `possible_score_range`: `[confirmed_min, confirmed_max]` computed from remaining unassessed domains (accounting for `-1` minimum if quantitative hepatic copper is unassessed, and `+max_points` for each unassessed domain), aiding clinicians when `confirmed_leipzig_score < 4` due to incomplete workup.

---

## 3. Complete 7-Domain EASL/AASLD Leipzig Scoring Matrix

Maximum confirmed score: **15 points** (`2 + 2 + 1 + 2 + 2 + 2 + 4`). Minimum confirmed score: **-1 point**.

| # | Leipzig Domain | Condition / Threshold | Points | Tri-State Rule when `UNASSESSED` |
| :-: | :--- | :--- | :-: | :--- |
| **1** | **Kayser-Fleischer (KF) Rings** *(exam_method: `SLIT_LAMP`, `BEDSIDE`, `UNSPECIFIED`)* | `PRESENT` (corneal copper ring observed)<br>`ABSENT` (negative; if `exam_method != SLIT_LAMP`, attaches clinical warning recommending formal slit-lamp exam) | **+2**<br>**0** | `0` pts; `"kayser_fleischer_rings"` added to `unassessed_domains` |
| **2** | **Neuropsychiatric Symptoms Suggestive of WD (or Typical Brain MRI)** | `PRESENT` (specialist-confirmed WD neuropsychiatric presentation **OR** typical T2/FLAIR/SWI MRI lesions in basal ganglia, thalamus, midbrain ["face of giant panda"], pons, or cerebellum)<br>`ABSENT` (specialist/MRI evaluation negative) | **+2**<br>**0** | `0` pts; `"neuropsychiatric_or_mri"` added to `unassessed_domains` |
| **3** | **Coombs-Negative Hemolytic Anemia** | `PRESENT` (direct antiglobulin [Coombs] negative hemolytic anemia; elevated serum/free copper treated as supporting context, not a hard gate)<br>`ABSENT` (evaluated and absent, or Coombs-positive) | **+1**<br>**0** | `0` pts; `"coombs_negative_hemolytic_anemia"` added to `unassessed_domains` |
| **4** | **24-Hour Urinary Copper Excretion** *(absence of acute hepatitis)* | `> 2× ULN` (`> 100 µg/24h` adult cutoff; modified ULN `40 µg/24h`, `> 80 µg/24h` pediatric `> 2× ULN`) **OR** normal basal with `> 5× ULN` (`> 200 µg/24h` / AASLD `> 500 µg/24h` post `2 × 500 mg` D-penicillamine challenge)<br>`1–2× ULN` (`40.0 – 100.0 µg/24h` adult / `40.0 – 80.0 µg/24h` strict 1–2× ULN)<br>Normal (`< 40.0 µg/24h` / `< 0.65 µmol/24h`) | **+2**<br><br>**+1**<br><br>**0** | `0` pts; `"urinary_copper_24h"` added to `unassessed_domains` |
| **5** | **Hepatic Copper (Liver Biopsy): Quantitative vs. Rhodanine Stain** | **5a. Quantitative Dry-Weight Hepatic Copper** *(primary)*:<br>• `> 250 µg/g` (`> 5× ULN`, where ULN = `50 µg/g`)<br>• `50 – 250 µg/g` (`1–5× ULN`)<br>• `< 50 µg/g` (Normal, `≤ 1× ULN`)<br>**5b. Rhodanine-Positive Hepatocytes** *(ONLY if 5a is `UNASSESSED`)*:<br>• `PRESENT` (positive rhodanine stain & quantitative `UNASSESSED`)<br>• `ABSENT` (negative rhodanine stain & quantitative `UNASSESSED`) | <br>**+2**<br>**+1**<br>**-1**<br><br>**+1**<br>**0** | `0` pts; `"hepatic_copper"` added to `unassessed_domains` **only if BOTH** quantitative copper and rhodanine stain are `UNASSESSED` |
| **6** | **Serum Ceruloplasmin** *(Nephelometric assay, LLN = 20 mg/dL)* | `< 10.0 mg/dL` (`< 0.10 g/L`)<br>`10.0 – 19.9 mg/dL` (`0.10 – 0.20 g/L`)<br>`≥ 20.0 mg/dL` (`≥ 0.20 g/L`, Normal) | **+2**<br>**+1**<br>**0** | `0` pts; `"serum_ceruloplasmin"` added to `unassessed_domains` |
| **7** | **ATP7B Molecular Genetic Analysis** *(ACMG/AMP Tiered)* | **2 disease-causing alleles** (`P`/`LP` on both alleles, homozygous or *in-trans* compound heterozygous)<br>**1 disease-causing allele** (single `P` or `LP` allele; heterozygous)<br>**0 disease-causing alleles** (wild-type, or `VUS` / `LB` / `B` only) | **+4**<br><br>**+1**<br><br>**0** | `0` pts; `"atp7b_genetics"` added to `unassessed_domains` |

---

## 4. Detailed Domain Specifications & Edge-Case Rules

### 4.1 ACMG/AMP *ATP7B* Variant Tiers (`P`, `LP`, `VUS`, `LB`, `B`)
Per EASL-ERN 2025 (p. 700) and ACMG/AMP 2015 variant interpretation standards, *ATP7B* sequence variants MUST be stratified into the 5 standard ACMG tiers rather than collapsed into a binary `0/1` flag:

| ACMG Tier | Code | Qualifies as Disease-Causing for Leipzig? | Clinical & Scoring Rule |
| :--- | :---: | :---: | :--- |
| **Pathogenic** | `P` | **Yes** | Counts as 1 disease-causing allele. Two `P` alleles (homozygous or *in trans*) = **+4 pts**. |
| **Likely Pathogenic** | `LP` | **Yes** | Counts as 1 disease-causing allele (treated equivalently to `P` for Leipzig scoring: `P+LP` or `LP+LP` = **+4 pts**; single `LP` = **+1 pt**). |
| **Variant of Uncertain Significance** | `VUS` | **No** | Scores **0 points** per EASL 2025 (*"a VUS should not be used in clinical decision making"*). Must be surfaced in an informational warning (`vus_detected = True`) recommending parental segregation / biochemical confirmation, without inflating `confirmed_leipzig_score`. |
| **Likely Benign** | `LB` | **No** | Scores **0 points**. |
| **Benign** | `B` | **No** | Scores **0 points**. |

#### Zygosity & Phase Rules
- **Biallelic (`+4` points)**: Exactly 2 alleles classified `P` or `LP` (either homozygous or compound heterozygous). If two `P`/`LP` variants are detected *in cis* (on the same chromosome) or phase is unconfirmed (`phase_confirmed == False`), the schema flags a clinical warning (`requires_phase_confirmation = True`); unless confirmed *in trans* or homozygous, clinical review is recommended, and if two distinct `P`/`LP` variants have `phase_status = "in_cis"`, they count as **1** affected chromosome (`+1 pt`), not 2!
- **Monoallelic (`+1` point)**: Exactly 1 allele classified `P` or `LP` (e.g., `P / WT`, `LP / WT`, `P / VUS`, `LP / LB`).
- **Zero Qualifying Alleles (`0` points)**: `WT / WT`, `VUS / WT`, `VUS / VUS`, `LB / B`. Note: If sequencing was performed and no `P`/`LP` variant was found, `status` is `ABSENT` (assessed, `0` pts), NOT `UNASSESSED`.
- **Legacy Binary Input Handling**: If a legacy record provides only `ATB7B Gene Mutation = 1` without ACMG tiers or allele count, the legacy adapter MUST flag `genetic_tier_unverified = True` and must NOT silently award `+4` points (awards conservative `+1` pending ACMG allele verification, or surfaces legacy-binary provenance in the audit note).

### 4.2 Quantitative Hepatic Copper vs. Rhodanine Histochemical Stain Rules
1. **Priority & Mutual Exclusivity**: Quantitative parenchymal copper measurement (`µg/g` dry liver weight) is the gold-standard biopsy metric and **strictly supersedes** histochemical rhodanine staining.
   - If `hepatic_copper_quantitative` is assessed (`status` in `{PRESENT, ABSENT}` with numeric `µg/g` dry weight):
     - `< 50.0 µg/g` (`≤ 1× ULN`): **-1 point** (diagnostic penalty against WD; note uneven copper distribution in cirrhotic nodules can occasionally cause false-low biopsy values).
     - `50.0 – 250.0 µg/g` (`1–5× ULN`): **+1 point**.
     - `> 250.0 µg/g` (`> 5× ULN`): **+2 points**.
     - **Rhodanine stain MUST be ignored for scoring (0 points)** even if positive, preventing double-counting of the same biopsy domain.
2. **Fallback to Rhodanine Stain**:
   - **ONLY IF** `hepatic_copper_quantitative.status == UNASSESSED`:
     - If `rhodanine_stain.status == PRESENT` (copper-associated protein / rhodanine-positive hepatocytes observed): **+1 point**.
     - If `rhodanine_stain.status == ABSENT` (rhodanine-negative hepatocytes): **0 points** (explicitly note low sensitivity of 11–56% in early-stage WD; does not receive `-1`!).
3. **Unassessed Biopsy Domain**:
   - If **both** `hepatic_copper_quantitative.status == UNASSESSED` and `rhodanine_stain.status == UNASSESSED`, the domain `"hepatic_copper"` is added to `unassessed_domains` with `0` points.

### 4.3 Coombs-Negative Hemolytic Anemia Criteria
Per EASL 2025 (p. 696, Table 6) and AASLD 2022 (Table 7, p. E60):
- **Required Components**:
  1. **Hemolytic Anemia Present**: Reduced hemoglobin / anemia with laboratory hemolysis markers (elevated reticulocyte count, low/undetectable serum haptoglobin, elevated LDH, elevated unconjugated/indirect bilirubin).
  2. **Negative Direct Antiglobulin Test (DAT / Coombs Negative)**: Excludes autoimmune hemolytic anemia (AIHA). If Coombs test is positive, this criterion is `ABSENT` (`0` points).
  3. **Serum / Free Copper Context (Supporting Note, Not Hard Gate)**: Total serum copper (~90% ceruloplasmin-bound) may remain normal or low when serum ceruloplasmin is profoundly suppressed. Therefore, `+1` point is awarded whenever Coombs-negative hemolytic anemia is `PRESENT`; elevated total or free (non-ceruloplasmin) serum copper is recorded as supporting evidence, and its absence triggers an explanatory note rather than blocking the `+1` point.
- **Tri-State Mapping**:
  - `PRESENT` (`+1 pt`): Coombs-negative hemolytic anemia confirmed.
  - `ABSENT` (`0 pts`): Coombs test / hemolysis workup performed and negative, or hemolysis is Coombs-positive.
  - `UNASSESSED` (`0 pts`): Coombs test / hemolysis workup has not been performed. Added to `unassessed_domains`.

### 4.4 24-Hour Urinary Copper Excretion & Acute Hepatitis / Challenge Rules
- **Basal 24h Urinary Copper**:
  - Standard modified ULN (AASLD 2022 Table 7 footnote b & EASL 2025 p. 698): **`40.0 µg/24h`** (`0.65 µmol/24h`).
  - **Normal** (`< 40.0 µg/24h`): `0` pts (`ABSENT`).
  - **Intermediate (`+1` pt)**: `40.0 – 100.0 µg/24h` (adult standard `40–100 µg/24h` per existing clinical panel; pediatric/strict `1–2× ULN` = `40.0 – 80.0 µg/24h` configurable in `clinical_thresholds.yaml` via `urinary_copper_mode`).
  - **Markedly Elevated (`+2` pts)**: `> 100.0 µg/24h` (adult diagnostic cutoff; `> 80.0 µg/24h` under strict `> 2× ULN` pediatric mode).
- **D-Penicillamine Challenge Exception (`+2` pts)**:
  - When basal 24h urinary copper is normal (`< 40.0 µg/24h`), if a standardized D-penicillamine challenge (`2 × 500 mg` oral D-penicillamine) yields 24h urinary copper `> 5× ULN` (`> 200.0 µg/24h` per EASL 2025 Table 6 / AASLD 500 µg/day or original 1,600 µg/24h), assign `+2` pts and **always attach a warning** noting that this challenge was validated primarily in pediatric cohorts and has lower specificity in adults or mild/asymptomatic disease.
- **Acute Hepatitis / Severe Transaminitis Caveat**:
  - In acute hepatitis / ALF, severe transaminitis (`ALT` or `AST > 200 U/L`), or chronic cholestasis (PBC, PSC, AIH), urinary copper may rise non-specifically; whenever elevated urinary copper (`+1` or `+2`) is scored alongside `acute_hepatitis_present == PRESENT` or severe transaminitis, a warning is attached advising specialist correlation.

### 4.5 Neuropsychiatric Symptoms or Typical Brain MRI
- **Formal Confirmation Requirement**:
  - `PRESENT` (`+2` pts): Documented specialist neurological/neuropsychiatric signs suggestive of WD (e.g., movement disorder, tremor, dystonia, dysarthria, ataxia, dysphagia, choreoathetosis, or characteristic psychiatric manifestations) **OR** typical brain MRI findings (T2/FLAIR/SWI hyperintensities in basal ganglia, thalamus, midbrain including "face of giant panda", pons, or cerebellum).
  - `ABSENT` (`0` pts): Formal neurological/neuropsychiatric examination (and/or brain MRI) performed and unremarkable for WD.
  - `UNASSESSED` (`0` pts): No formal specialist neurological/MRI evaluation recorded. Added to `unassessed_domains`.
- **Separation from Intake Screening Scores**: The numeric `Neurological Symptoms Score` (0–10) and `Psychiatric Symptoms` screening indicator used by the 4-model ML ensemble are preserved for ML feature parity, but **do not** automatically confer `+2` Leipzig points unless `neuropsychiatric_or_mri` is explicitly assessed as `PRESENT`.

---

## 5. Diagnostic Classification Output Contract

Every Leipzig evaluation MUST return a structured result containing:
1. `confirmed_leipzig_score` (`int`): Sum of confirmed points across assessed domains (`-1` to `15`).
2. `diagnostic_category` (`str`):
   - `confirmed_leipzig_score >= 4` -> `"ESTABLISHED_HIGHLY_LIKELY"` (*Diagnosis of Wilson disease highly likely / established*)
   - `2 <= confirmed_leipzig_score <= 3` -> `"PROBABLE"` (*Diagnosis probable — further investigations required*)
   - `confirmed_leipzig_score <= 1` -> `"UNLIKELY"` (*Diagnosis unlikely based on currently assessed domains*)
3. `unassessed_domains` (`list[str]`): Explicit list of Leipzig domain keys currently in `UNASSESSED` state.
4. `assessed_domains` (`list[str]`): Explicit list of Leipzig domain keys in `PRESENT` or `ABSENT` state.
5. `possible_min_score` & `possible_max_score` (`int`): Exact theoretical bounds if all `unassessed_domains` were subsequently tested.
6. `domain_breakdown` (`dict[str, DomainScoreDetail]`): Per-domain `status` (`PRESENT`/`ABSENT`/`UNASSESSED`), `points`, `rationale`, `guideline_rule`, and `warnings` (e.g., `VUS` detected, rhodanine superseded by quantitative copper, acute-phase ceruloplasmin caution).
7. `completeness_ratio` (`float`): `len(assessed_domains) / 7.0`.

---

## 6. Compatibility with Existing 23-Feature ML Pipeline

- **Zero ML Weight Modification**: `wilson_artifacts/` (`xgb.joblib`, `logreg_base.joblib`, `rf.joblib`, `svm.joblib`, `meta_model.joblib`, `calibrator.joblib`, `preprocessor.joblib`) and `model.py` ensemble weights remain completely frozen in Phase 1 Step 1.1.
- **23-Feature Projection Adapter**: The Pydantic patient schema (`PatientClinicalRecord`) exposes a `to_ml_feature_dict()` method that projects the 23 canonical ML features (`Age`, `Sex`, ..., `ATB7B Gene Mutation`, `BMI`) into the exact column names expected by `preprocessor.joblib`, converting `UNASSESSED` to `None`/`np.nan` so `SimpleImputer(strategy="median" / "most_frequent")` handles missingness cleanly without fabricating zeros.
