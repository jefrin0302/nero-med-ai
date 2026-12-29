# Model Card: NeuroMed AI Wilson Disease Clinical Stacking Ensemble (`v4.0.0-robust-stacking`)

Prepared in accordance with **TRIPOD+AI** (Collins et al., *BMJ* 2024) and **FDA Good Machine Learning Practice (GMLP)** principles.

---

## 1. Model Details & Architecture

- **Model Name / Version**: NeuroMed AI Wilson Disease Ensemble — `v4.0.0-robust-stacking` (`wilson_artifacts/`)
- **Task**: Binary statistical risk estimation (`Is_Wilson_Disease`: `0` vs. `1`) supporting specialist diagnostic evaluation of suspected Wilson disease.
- **Model Architecture**:
  - **Preprocessing (`preprocessor.joblib`)**: `ColumnTransformer` applying `SimpleImputer(strategy="median")` + `RobustScaler(quantile_range=(25.0, 75.0))` to 19 numeric inputs and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` to 4 categorical inputs (30 processed features total).
  - **4 Base Estimators**:
    1. `XGBoost` (`XGBClassifier`: `n_estimators=100`, `max_depth=5`, `learning_rate=0.1`)
    2. `LogisticRegression` (`C=1.0`, `max_iter=1000`, `class_weight="balanced"`)
    3. `RandomForestClassifier` (`n_estimators=100`, `max_depth=12`, `class_weight="balanced"`)
    4. `SVC` (`kernel="rbf"`, `C=1.0`, `probability=True`, `class_weight="balanced"`)
  - **Meta-Learner (`meta_model.joblib`)**: `LogisticRegression` trained on 5-fold stratified OOF predictions (`coef_ = [4.1115, 4.0372, 4.0789, 4.0303]`, `intercept_ = -8.1344`).
  - **Calibration (`calibrator.joblib`)**: `CalibratedClassifierCV(method="isotonic", cv="prefit")` with 4 observed knot thresholds (`X_thresholds_ = [-8.1343, -4.6598, 1.8039, 8.1232]`, `y_thresholds_ = [0.0, 0.0, 1.0, 1.0]`).
- **Clinical Guardrail Integration (Phase 1 & Phase 2)**:
  - In production (`app.py`), ML predictions are strictly separated from and guarded by the deterministic 7-domain EASL/AASLD Leipzig scorer (`clinical_schema.py`) and Phase 2 safety envelope (`clinical_safety.py`).

---

## 2. Intended Use & Target Population

- **Intended Use**: Informational Clinical Decision Support (CDSS) assisting board-certified hepatologists, gastroenterologists, neurologists, and clinical staff in stratifying suspected Wilson disease risk and prioritizing specialist workups.
- **Target Population**: Pediatric and adult patients undergoing evaluation for unexplained transaminitis, acute liver injury/failure, movement disorders, neuropsychiatric decline, or first-degree cascade screening.
- **Out-of-Scope / Non-Intended Use**: **NOT** an autonomous diagnostic device; **NOT** validated for standalone exclusion of Wilson disease; **NOT** intended to direct chelation initiation or dosing without specialist confirmation.

---

## 3. Training Data & Known Limitations

- **Training Dataset**: `Wilson_disease_dataset.csv` (Synthetic Cohort V1, `N = 59,998`: `19,998` positive / `40,000` control).
- **Critical Training Data Limitations**:
  1. **Synthetic Origin**: Trained entirely on synthetically generated data, not real-world EHR or clinical registry cohorts.
  2. **Deterministic Shortcut Variables**: V1 controls have `0%` prevalence of Kayser-Fleischer rings and *ATP7B* mutations, and zero ceruloplasmin overlap (`[0.94, 19.57]` in cases), alongside non-physiological negative lab values (`-0.41 mg/dL` ceruloplasmin, `-14.94 µg/24h` urinary copper).
  3. **In-Sample Leakage & Imputation Skew**: `model.py` fitted `preprocessor.joblib` prior to `train_test_split`, producing abnormal imputation medians (`Ceruloplasmin = 16.695 mg/dL`, `Copper in Urine = 94.583 µg/24h`, `Family History = 1.0`) that inflate false-positive risk when inputs are missing.
  4. **Isotonic Step-Function Overconfidence**: Only 4 isotonic knots exist in `calibrator.joblib`, causing probabilities to saturate to `0.0` or `1.0` with poor out-of-distribution probability smoothness.

---

## 4. Quantitative Performance & Calibration Metrics

| Evaluation Cohort | N (Pos/Neg) | AUROC | AUPRC | Brier Score | ECE (10 bins) | Sensitivity | Specificity | PPV | NPV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V1 Holdout (`meta_info.json`)** | 12,000 (4k/8k) | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **V2 Stratified Sample (`external_validation.py`)** | 4,999 (1,666/3,333) | 0.9693 | 0.8988 | 0.1248 | 0.1673 | 0.9934 | 0.6496 | 0.5863 | 0.9949 |
| **US Differential Vignettes — Raw ML** | 18 (9/9) | 0.8889 | 0.8182 | 0.1705 | 0.2255 | 1.0000 | 0.5556 | 0.6923 | 1.0000 |
| **US Differential Vignettes — Combined (ML + Phase 1/2)** | 18 (9/9) | 0.8889 | 0.8182 | 0.2067 | 0.2579 | 1.0000 | 0.4444 | 0.6429 | 1.0000 |

- **Phase 2 Safety Trigger Recall (US Vignettes)**: **`100%`** (all ALF, New Wilson Index `>= 11`, Korman dual-positive, Korman `AST/ALT > 2.2`, and D-penicillamine paradoxical worsening triggers detected).

---

## 5. Subgroup Performance (`us_differential_vignettes.json`, Raw ML)

| Subgroup Axis | Subgroup Bucket | N (Pos/Neg) | Sensitivity | Specificity | AUROC | Brier | ECE (10 bins) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Age Bracket** | `<18` | 5 (3/2) | 1.0000 | 0.0000 | 1.0000 | 0.1707 | 0.2613 |
| | `18–40` | 8 (5/3) | 1.0000 | 0.3333 | 0.6667 | 0.2660 | 0.2947 |
| | `>40` | 5 (1/4) | 1.0000 | 1.0000 | 1.0000 | 0.0175 | 0.0790 |
| **Clinical Phenotype** | `Hepatic-predominant` | 10 (5/5) | 1.0000 | 0.6000 | 0.8000 | 0.2215 | 0.2752 |
| | `Neurologic/Mixed` | 5 (3/2) | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| | `Asymptomatic/Other` | 3 (1/2) | 1.0000 | 0.0000 | 1.0000 | 0.2845 | 0.4354 |
| **Biological Sex** | `Female` | 7 (4/3) | 1.0000 | 0.0000 | 0.6667 | 0.3484 | 0.3803 |
| | `Male` | 11 (5/6) | 1.0000 | 0.8333 | 1.0000 | 0.0573 | 0.1269 |
| **Data Completeness** | `<50%` Leipzig Assessed | 4 (2/2) | 1.0000 | 0.5000 | 1.0000 | 0.1037 | 0.1610 |
| | `>=50%` Leipzig Assessed | 14 (7/7) | 1.0000 | 0.5714 | 0.8571 | 0.1896 | 0.2439 |

*Note*: Subgroup sample sizes in `us_differential_vignettes.json` are small (`N = 3–14`) and designed for differential stress-testing rather than population prevalence estimation.

---

## 6. Clinical Contraindications, Failure Modes & Governance

1. **Acute Hepatitis / Severe Necrosis Mimics**: Extreme transaminitis (e.g., Acetaminophen ALF `ALT 3800 / AST 3400` or Autoimmune Hepatitis `ALT 320 / AST 260`) induces `ml_prob = 1.0000` false positives in the raw ML model. Clinicians MUST evaluate Korman ratios (`ALP/TB < 4.0`, `AST/ALT > 2.2`), Coombs-negative hemolysis, and viral/toxic/autoimmune serologies.
2. **Chronic Cholestatic Mimics (PSC / PBC)**: Can elevate both 24h urinary copper and hepatic parenchymal copper (`Leipzig >= 4`); elevated ALP (`> 2× ULN`), normal ceruloplasmin, and wild-type *ATP7B* must trigger cholangiopathy/autoimmune exclusion.
3. **Incomplete Workups (`<50%` completeness)**: Missing `Free Copper` or `Ceruloplasmin` triggers abnormal median imputation in `preprocessor.joblib`, elevating false-positive probability in pediatric MASLD/Gilbert controls (`US-CTRL-07`, `US-CTRL-09`).
4. **Mandatory Specialist Sign-Off**: All clinical cutoffs in `config/clinical_thresholds.yaml` currently carry `review_status: PENDING_CLINICAL_SIGN_OFF` and require formal hepatology/neurology review and real-world retrospective US clinical validation before deployment.
