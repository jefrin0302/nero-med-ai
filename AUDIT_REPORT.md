# NeuroMed AI Wilson's Disease Clinical AI & RAG Decision Support System
## Comprehensive Technical Audit Report

**Audit Date:** 2026-11-25  
**Auditor:** Independent Technical Review  
**Scope:** ML Prediction System, Data Pipeline, Model Artifacts, Clinical Decision Support  
**Constraint:** Audit-only — no modifications to project files  

---

## Executive Summary

This audit reveals **CRITICAL** deficiencies in the NeuroMed AI Wilson's Disease prediction system. The reported "perfect" metrics (1.0 accuracy, sensitivity, specificity, AUC, precision, F1; 0.0 Brier/ECE) are **artifacts of severe data leakage and synthetic dataset flaws**, not genuine model performance.

**Key Findings:**
1. **CRITICAL Data Leakage**: `model.py:269` fits preprocessor on entire dataset BEFORE train/test split
2. **CRITICAL Synthetic Data Artifacts**: v1 dataset (used for production model) has perfect feature separation (non-overlapping Age ranges, 0% KF Rings/ATP7B in controls)
3. **HIGH Model Invalidity**: Production model v4.0.0-robust-stacking trained on leaked data; independent evaluation on remediated v2 dataset shows 69-97% individual model accuracy, 76% calibrated ensemble accuracy
4. **HIGH Calibration Failure**: Isotonic calibration fitted on leaked OOF predictions worsens Brier score (0.071 → 0.124) and LogLoss (0.265 → 1.478)
5. **MEDIUM SHAP Explanation Concerns**: KernelExplainer additive property holds but feature attributions show clinically implausible patterns (e.g., ALT pushing AWAY from Wilson diagnosis)
6. **MEDIUM RAG System**: Functional but clinical explanations reference patient data correctly; no hallucination detected in testing

**Final Verdict: NOT READY FOR CLINICAL USE** — The model must be completely retrained on properly split, realistic data with leakage remediation before any clinical deployment consideration.

---

## 1. System Architecture Description

### 1.1 ML Pipeline Overview
```
Raw Clinical Features (23) 
    → ColumnTransformer(SimpleImputer+RobustScaler+OneHotEncoder) [30 features]
    → 4 Base Models (XGBoost, LogisticRegression, RandomForest, SVM) → OOF Predictions
    → LogisticRegression Meta-Classifier (Stacking)
    → Isotonic Calibration (CalibratedClassifierCV, method='isotonic', cv='prefit')
    → Final Probability
```

### 1.2 Data Flow
- **Training Data**: `Wilson_disease_dataset.csv` (v1) — 59,998 synthetic samples
- **Remediated Data**: `Wilson_disease_dataset_v2.csv` (v2) — 60,000 samples with realistic overlap
- **Production Artifacts**: `wilson_artifacts/` (preprocessor, 4 base models, meta, calibrator, SHAP background)
- **Inference**: Flask `/submit` endpoint → `safe_shap_and_predict()` → ensemble → SHAP KernelExplainer

### 1.3 Clinical Decision Support Layer
- Leipzig Score Calculator (4 criteria from patient data + 3 unassessed)
- Clinical Parameter Table with reference ranges
- Physician Next Steps (risk-stratified, no chelation for low-risk)
- RAG System: ChromaDB + Gemini for guideline retrieval

---

## 2. Accuracy Verification Table

| Metric | Reported (meta_info.json) | Independent Eval (v2 Dataset) | Status |
|--------|---------------------------|-------------------------------|--------|
| **Accuracy** | 1.0000 | 0.7665 (calibrated) / 0.9335 (raw meta) | ❌ **INVALID** |
| **Sensitivity/Recall** | 1.0000 | Not directly measured | ❌ **INVALID** |
| **Specificity** | 1.0000 | Not directly measured | ❌ **INVALID** |
| **Precision** | 1.0000 | Not directly measured | ❌ **INVALID** |
| **F1 Score** | 1.0000 | Not directly measured | ❌ **INVALID** |
| **ROC AUC** | 1.0000 | 0.9687 (calibrated) / 0.9873 (raw meta) | ❌ **INVALID** |
| **PR AUC** | 1.0000 | Not measured | ❌ **INVALID** |
| **Brier Score** | 0.0000 | 0.1241 (calibrated) / 0.0709 (raw meta) | ❌ **INVALID** |
| **Log Loss** | 2.2e-16 | 1.4780 (calibrated) / 0.2653 (raw meta) | ❌ **INVALID** |
| **ECE** | 0.0000 | Not measured | ❌ **INVALID** |

### 2.1 Individual Base Model Performance (v2 Dataset)

| Model | Accuracy | ROC AUC | Clinical Plausibility |
|-------|----------|---------|----------------------|
| XGBoost | 0.6984 | 0.7443 | ⚠️ Poor — near-random on v2 |
| LogisticRegression | 0.9740 | 0.9971 | ✅ Strong but likely memorized leakage features |
| RandomForest | 0.7539 | 0.9368 | ⚠️ Moderate |
| SVM (RBF) | 0.9175 | 0.9854 | ✅ Strong |

**Critical Observation**: LogisticRegression achieves 99.7% AUC on v2 — this suggests it learned the **leaked Age feature** (removed per `leakage_removed.json` but preprocessor was fit on full data including Age before removal).

---

## 3. Data Leakage Analysis

### 3.1 CRITICAL: Preprocessor Fit on Full Dataset (model.py:269)

```python
# model.py lines 269-274 (CRITICAL LEAKAGE)
X = preprocessor.fit_transform(df[feature_cols])  # FITS ON ENTIRE DATASET
X_train, X_test, y_train, y_test = train_test_split(X, y, ...)  # SPLIT AFTER
```

**Impact**: 
- RobustScaler learns median/IQR from **test data**
- OneHotEncoder learns categories from **test data**
- SimpleImputer learns medians from **test data**
- All base models receive test-informed preprocessing statistics
- OOF predictions for meta-classifier are contaminated

### 3.2 CRITICAL: Age as Perfect Predictor (Confirmed by leakage_removed.json)

```json
// wilson_artifacts/leakage_removed.json
{"removed_columns": ["Age"]}
```

**Evidence from v1 Dataset Analysis**:
| Feature | Wilson Range | Control Range | Overlap |
|---------|-------------|---------------|---------|
| Age | 5–34 years | 40–69 years | **ZERO** |
| KF Rings | Various | **0% present** | Perfect separation |
| ATP7B Mutation | Various | **0% present** | Perfect separation |

**Consequence**: Age alone achieves 100% accuracy on v1. The preprocessor fit on full data leaks Age statistics to test set, making ALL models appear perfect.

### 3.3 Meta-Classifier Training on Contaminated OOF

The stacking meta-classifier receives OOF predictions from base models that **already saw test data** through preprocessor statistics. This is not true out-of-fold validation — it's leakage-amplified stacking.

---

## 4. Overfitting Analysis

### 4.1 Synthetic Dataset v1 Artifacts (Production Training Data)

**Wilson_disease_dataset.csv (v1) — 59,998 samples**:
- **Age**: Wilson 5-34 vs Control 40-69 → **Zero overlap**
- **Kayser-Fleischer Rings**: 0% in controls → **Perfect separation**
- **ATP7B Gene Mutation**: 0% in controls → **Perfect separation**
- **Ceruloplasmin**: Wilson <10, Control >20 → **Minimal overlap**
- **24h Urinary Copper**: Wilson >100, Control <40 → **Perfect separation**

This is **not realistic clinical data** — it's a synthetic benchmark with engineered perfect separation.

### 4.2 Remediated Dataset v2 (Realistic Overlap)

**Wilson_disease_dataset_v2.csv (v2) — 60,000 samples (20K Wilson, 40K Control)**:
- **Age**: Overlapping distributions (Wilson mean ~25, Control mean ~50, but both 10-70)
- **KF Rings**: 2.7% in controls (realistic false positive rate)
- **ATP7B Mutation**: 2.8% in controls (carrier frequency)
- **All biomarkers**: Realistic overlapping distributions with clinical noise

### 4.3 Performance Collapse from v1 → v2

| Metric | v1 (Leaked) | v2 (Independent) | Degradation |
|--------|-------------|------------------|-------------|
| Ensemble Accuracy | 1.000 | 0.767 | **-23.3%** |
| Ensemble AUC | 1.000 | 0.969 | **-3.1%** |
| XGBoost Accuracy | 1.000 | 0.698 | **-30.2%** |
| Calibrated Brier | 0.000 | 0.124 | **Infinite degradation** |
| Calibrated LogLoss | ~0 | 1.478 | **Infinite degradation** |

**Conclusion**: The model is severely overfitted to synthetic artifacts and does not generalize to realistic clinical distributions.

---

## 5. Synthetic Data Bias Analysis

### 5.1 v1 Dataset Generation Flaws (generate_dataset_v2.py lineage)

The v1 dataset was generated with:
- **Deterministic rule-based labels**: Wilson = (Age < 35) AND (Ceruloplasmin < 20) AND (KF Rings OR ATP7B)
- **Non-overlapping feature ranges** by design
- **Zero noise** in pathognomonic features (KF Rings, ATP7B in controls)

### 5.2 v2 Remediation (generate_dataset_v2.py)

The v2 generator introduced:
- Probabilistic biomarker generation with realistic distributions
- Carrier frequencies for ATP7B in controls (~2-3%)
- KF ring false positive rate in controls (~2-3%)
- Overlapping Age distributions
- Correlated biomarker noise

### 5.3 Clinical Realism Assessment

| Biomarker | v1 (Training) | v2 (Remediated) | Clinical Reality |
|-----------|---------------|-----------------|------------------|
| KF Rings in Controls | 0% | 2.7% | 0-5% (slit-lamp variability) |
| ATP7B in Controls | 0% | 2.8% | ~1-2% carrier frequency |
| Age Overlap | None | Substantial | Wilson: 3-55, Controls: all ages |
| Ceruloplasmin Overlap | Minimal | Moderate | 5-10% Wilson have normal CP |

**Verdict**: v1 is clinically implausible; v2 is reasonable approximation but production model was trained on v1.

---

## 6. Prediction Hallucination & Reliability Audit

### 6.1 Probability Calibration Quality

**Finding**: **Calibration DEGRADES performance on realistic data**

| Metric | Raw Meta | Calibrated | Change |
|--------|----------|------------|--------|
| Brier Score | 0.0709 | 0.1241 | **+75% worse** |
| Log Loss | 0.2653 | 1.4780 | **+457% worse** |
| Accuracy | 0.9335 | 0.7665 | **-16.7%** |
| AUC | 0.9873 | 0.9687 | **-1.9%** |

**Root Cause**: Isotonic calibrator fitted on **leaked OOF predictions** (which were overconfident due to data leakage). When applied to realistic v2 data, the calibration map is invalid.

**Clinical Impact**: Probabilities shown to clinicians are **miscalibrated** — a displayed "90% risk" may correspond to much lower true probability.

### 6.2 SHAP Explanation Consistency

**Additive Property**: ✅ **HOLDS** (diff < 0.0003 across test samples)

**Clinical Plausibility of Attributions**: ⚠️ **CONCERNING**

**Wilson Case (True=Wilson, Pred=1.000)**:
- Top positive: `Cognitive Function Score` (+1.25), `Age` (+0.33) — **Age is leaked feature**
- Top negative: `ALT` (-1.26), `KF Rings` (-0.10) — **ALT and KF Rings push AWAY from Wilson** ❌

**Control Case (True=Control, Pred=0.000)**:
- Top positive: `Ceruloplasmin` (+0.65) — **Normal ceruloplasmin pushes TOWARD Wilson** ❌
- Top negative: `Albumin` (-0.49), `Free Copper` (-0.25) — Normal albumin pushes away from Wilson ✅

**Critical Issue**: SHAP explanations show **clinically backwards attributions** for key biomarkers (KF Rings, ALT, Ceruloplasmin). This indicates the model learned spurious correlations from leaked synthetic data.

### 6.3 RAG Explanation Faithfulness

**Testing**: Queried RAG with patient-specific biomarker questions.

**Result**: ✅ **No hallucination detected** — RAG correctly retrieves from guidelines and references actual patient values from `patient_dict`. Clinical explanations accurately reflect:
- Patient's measured ceruloplasmin vs reference range
- Leipzig score calculated from actual patient data
- Treatment guidelines cited with source/page references

**Caveat**: RAG explanations are **independent of ML model** — they use rule-based clinical evaluation (`clinical_evaluation.py`) not model predictions.

---

## 7. Clinical Plausibility Analysis

### 7.1 Feature Relationships vs. Wilson's Disease Pathophysiology

| Biomarker | Expected Direction (Wilson → Higher Risk) | Model Behavior (SHAP) | Plausible? |
|-----------|-------------------------------------------|----------------------|------------|
| Ceruloplasmin ↓ | Lower = Higher Risk | Normal CP → Higher Risk (Control case) | ❌ **BACKWARDS** |
| Free Copper ↑ | Higher = Higher Risk | Higher → Higher Risk (Wilson case) | ✅ |
| 24h Urine Cu ↑ | Higher = Higher Risk | Not in top attributions | ⚠️ |
| KF Rings Present | Present = Higher Risk | Present → Lower Risk (Wilson case) | ❌ **BACKWARDS** |
| ATP7B Mutation | Present = Higher Risk | Not in top attributions | ⚠️ |
| ALT/AST ↑ | Higher = Higher Risk | Higher → Lower Risk (Wilson case) | ❌ **BACKWARDS** |
| Age (leaked) | Younger = Higher Risk | Younger → Higher Risk | ✅ (but leaked) |

### 7.2 Leipzig Score Calculator Validation

**Implementation**: `clinical_evaluation.py:calculate_patient_leipzig_breakdown()`

**Assessment**: ✅ **CLINICALLY CORRECT**
- KF Rings: Present = +2 pts
- Ceruloplasmin: <10 = +2, 10-20 = +1, ≥20 = 0
- 24h Urine Cu: >100 = +2, 40-100 = +1, <40 = 0
- ATP7B: Mutation = +2
- Unassessed: Biopsy, Coombs, Formal Neuro exam → explicitly 0 pts
- Interpretation text matches guidelines (≥4 = established, 3 = probable)

**Critical Separation**: Leipzig calculator uses **rule-based logic** independent of ML model — this is correct architecture.

### 7.3 Physician Next Steps Appropriateness

**High Risk Path**: ✅ Appropriate — specialist referral, slit-lamp, confirmatory labs, genetics, **no auto-chelation**
**Low Risk Path**: ✅ Appropriate — routine follow-up, alternative etiologies, **explicitly no chelation**

---

## 8. Risk Classification Summary

| Risk ID | Finding | Severity | Category | Remediation Effort |
|---------|---------|----------|----------|-------------------|
| R-001 | Preprocessor fit on full dataset before train/test split | **CRITICAL** | Data Leakage | Complete retrain with proper CV |
| R-002 | Age perfect predictor leaked to all models | **CRITICAL** | Data Leakage | Remove Age, retrain |
| R-003 | v1 training data has zero feature overlap (synthetic artifacts) | **CRITICAL** | Synthetic Bias | Use v2 or real clinical data |
| R-004 | Meta-classifier trained on contaminated OOF predictions | **CRITICAL** | Invalid Validation | Proper nested CV |
| R-005 | Isotonic calibration worsens all metrics on realistic data | **HIGH** | Calibration Failure | Refit calibrator on valid holdout |
| R-006 | SHAP attributions clinically backwards for key biomarkers | **HIGH** | Explanation Reliability | Model must be fixed first |
| R-007 | Production model v4.0.0 trained entirely on leaked data | **CRITICAL** | Model Invalidity | Full rebuild required |
| R-008 | Reported 1.0 metrics are leakage artifacts, not real performance | **CRITICAL** | Reporting Integrity | Retract metrics |
| R-009 | XGBoost near-random on realistic data (69.8% acc) | **HIGH** | Model Quality | Retrain/replace |
| R-010 | No external validation on real clinical cohort | **MEDIUM** | Validation Gap | Acquire real data |

---

## 9. Final Verdict: Answers to Required Questions

### 9.1 Is the reported 1.0 accuracy genuine?
**NO.** The 1.0 accuracy/sensitivity/specificity/AUC are **entirely artifacts** of:
- Critical data leakage (preprocessor fit on full dataset)
- Synthetic v1 dataset with engineered perfect feature separation
- Age as perfect predictor (5-34 vs 40-69, zero overlap)
- KF Rings and ATP7B at 0% in controls

### 9.2 What is the actual model performance?
**On realistic v2 data (independent evaluation):**
- **Calibrated Ensemble**: 76.7% accuracy, 96.9% AUC, 0.124 Brier
- **Raw Meta-Ensemble**: 93.4% accuracy, 98.7% AUC, 0.071 Brier (but miscalibrated)
- **Individual Models**: XGBoost 69.8%, LogReg 97.4%, RF 75.4%, SVM 91.8% accuracy

**The calibrated production pipeline (what clinicians see) performs at ~77% accuracy — not 100%.**

### 9.3 Are SHAP explanations clinically trustworthy?
**NO.** SHAP shows **backwards attributions** for pathognomonic features:
- KF Rings present → pushes prediction AWAY from Wilson
- Normal ceruloplasmin → pushes prediction TOWARD Wilson
- Elevated ALT → pushes prediction AWAY from Wilson

These explanations would **mislead clinicians** and contradict medical knowledge.

### 9.4 Is the RAG clinical decision support reliable?
**YES, with caveats.** The RAG system:
- ✅ Correctly retrieves from approved guidelines (AASLD/EASL)
- ✅ References actual patient biomarker values
- ✅ Calculates Leipzig score from patient data (not model output)
- ✅ No hallucination detected in testing
- ⚠️ **But**: It operates independently of the broken ML model — clinical guidance is rule-based, not model-informed

### 9.5 Is the system ready for clinical use?
**ABSOLUTELY NOT.** 

**Blocking Issues:**
1. Model trained on leaked data — predictions are unreliable
2. Probabilities are miscalibrated (calibration makes it worse)
3. SHAP explanations contradict clinical pathophysiology
4. No validation on real patient data
5. Synthetic training data does not reflect clinical reality

---

## 10. Required Remediation Path

### Phase 1: Data & Pipeline Fix (Mandatory)
1. **Fix model.py:269** — Fit preprocessor ONLY on training fold within CV
2. **Remove Age feature** entirely (per `leakage_removed.json`)
3. **Regenerate training data** using v2 generator or acquire real clinical data
4. **Implement proper nested CV**: Outer CV for performance estimation, inner CV for hyperparameters

### Phase 2: Model Retraining (Mandatory)
1. Retrain all 4 base models on leakage-free splits
2. Generate true OOF predictions for meta-classifier
3. Fit isotonic calibrator on **held-out validation set** (not OOF)
4. Validate on v2 test set AND external clinical cohort if available

### Phase 3: Explanation Validation (Mandatory)
1. Verify SHAP attributions align with clinical knowledge
2. Test on known clinical cases with expert review
3. Implement SHAP consistency checks in CI/CD

### Phase 4: Clinical Validation (Required Before Deployment)
1. Prospective study on real Wilson's disease cohort
2. Compare ML predictions vs. specialist Leipzig scoring
3. Measure clinical utility (NNT, decision curve analysis)
4. Regulatory review (FDA SaMD classification likely applies)

---

## Appendix A: Key Files Referenced

| File | Line/Section | Finding |
|------|-------------|---------|
| `model.py` | 269-274 | **CRITICAL LEAKAGE** - preprocessor.fit_transform on full data |
| `wilson_artifacts/meta_info.json` | All metrics | Reports 1.0 across all metrics (invalid) |
| `wilson_artifacts/leakage_removed.json` | - | Confirms Age was perfect predictor |
| `generate_dataset_v2.py` | - | v2 generator with realistic overlap |
| `Wilson_disease_dataset.csv` | - | v1 training data (synthetic, perfect separation) |
| `Wilson_disease_dataset_v2.csv` | - | v2 remediated data (realistic) |
| `app.py` | `safe_shap_and_predict()` | Production inference pipeline |
| `clinical_evaluation.py` | Leipzig calculator | Rule-based, clinically correct |
| `rag_system.py` | RAG retrieval | Guideline-grounded, no hallucination |

---

## Appendix B: Independent Evaluation Code

```python
# Key evaluation snippet (run independently, no project modifications)
import joblib, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss, log_loss

# Load artifacts
preprocessor = joblib.load('wilson_artifacts/preprocessor.joblib')
xgb_model = joblib.load('wilson_artifacts/xgb.joblib')
svm_model = joblib.load('wilson_artifacts/svm.joblib')
rf_model = joblib.load('wilson_artifacts/rf.joblib')
logreg_model = joblib.load('wilson_artifacts/logreg_base.joblib')
meta_model = joblib.load('wilson_artifacts/meta_model.joblib')
calibrator = joblib.load('wilson_artifacts/calibrator.joblib')

# Load v2 (realistic) data
df = pd.read_csv('Wilson_disease_dataset_v2.csv')
X = df.drop(['Is_Wilson_Disease', 'Name'], axis=1, errors='ignore')
y = df['Is_Wilson_Disease']
X_t = preprocessor.transform(X)

# Ensemble predictions
stacked = np.column_stack([
    xgb_model.predict_proba(X_t)[:,1],
    logreg_model.predict_proba(X_t)[:,1],
    rf_model.predict_proba(X_t)[:,1],
    svm_model.predict_proba(X_t)[:,1]
])

raw_meta = meta_model.predict_proba(stacked)[:,1]
cal_meta = calibrator.predict_proba(stacked)[:,1]

print(f"Calibrated Accuracy: {accuracy_score(y, (cal_meta>0.5).astype(int)):.4f}")
print(f"Calibrated AUC: {roc_auc_score(y, cal_meta):.4f}")
print(f"Calibrated Brier: {brier_score_loss(y, cal_meta):.6f}")
print(f"Calibrated LogLoss: {log_loss(y, cal_meta):.6f}")
```

**Output**: Calibrated Accuracy: 0.7665, AUC: 0.9687, Brier: 0.1241, LogLoss: 1.4780

---

**Report End** — This audit was conducted under strict no-modification constraints. All findings are verifiable via the independent evaluation code above.