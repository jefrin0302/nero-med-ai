"""
validation/external_validation.py

Phase 3 (AI Validation) — Reproducible External Validation, Calibration,
Subgroup Stratification, and Combined System Evaluation Engine for NeuroMed AI.

Computes:
- AUROC, AUPRC, Brier Score, Expected Calibration Error (ECE, 10 bins),
  Sensitivity, Specificity, PPV, and NPV.
- Subgroup performance across Age brackets (<18, 18-40, >40), Clinical Phenotype
  (Hepatic-predominant, Neurologic/Mixed, Asymptomatic/Other), Biological Sex,
  and Data Completeness (<50% vs >=50% assessed Leipzig domains).
- Side-by-side comparison of Raw ML Ensemble vs. Combined System
  (ML + Phase 1 Leipzig + Phase 2 Clinical Safety Envelope).
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

# Ensure workspace root is importable when executed as a script
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from clinical_safety import evaluate_clinical_safety
from clinical_schema import PatientClinicalSchema, evaluate_leipzig_score, load_clinical_thresholds


CANONICAL_ML_COLUMNS = [
    "Age",
    "Sex",
    "Ceruloplasmin Level",
    "Copper in Blood Serum",
    "Free Copper in Blood Serum",
    "Copper in Urine",
    "ALT",
    "AST",
    "Total Bilirubin",
    "Albumin",
    "Alkaline Phosphatase (ALP)",
    "Prothrombin Time / INR",
    "Gamma-Glutamyl Transferase (GGT)",
    "Kayser-Fleischer Rings",
    "Neurological Symptoms Score",
    "Psychiatric Symptoms",
    "Cognitive Function Score",
    "Family History",
    "ATB7B Gene Mutation",
    "Region",
    "Socioeconomic Status",
    "Alcohol Use",
    "BMI",
]


def compute_ece(y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) over equal-width probability bins."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    if len(yt) == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        if np.any(mask):
            bin_acc = float(np.mean(yt[mask]))
            bin_conf = float(np.mean(yp[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_classification_and_calibration_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    y_pred: Optional[Sequence[int]] = None,
    threshold: float = 0.50,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Computes AUROC, AUPRC, Brier, ECE (10 bins), Sensitivity, Specificity, PPV, NPV."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    if y_pred is None:
        pred = (yp >= threshold).astype(int)
    else:
        pred = np.asarray(y_pred, dtype=int)

    n = int(len(yt))
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))

    tp = int(np.sum((yt == 1) & (pred == 1)))
    tn = int(np.sum((yt == 0) & (pred == 0)))
    fp = int(np.sum((yt == 0) & (pred == 1)))
    fn = int(np.sum((yt == 1) & (pred == 0)))

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else None
    accuracy = float((tp + tn) / n) if n > 0 else None

    if len(np.unique(yt)) >= 2:
        auroc: Optional[float] = float(roc_auc_score(yt, yp))
        auprc: Optional[float] = float(average_precision_score(yt, yp))
    else:
        auroc = None
        auprc = None

    brier = float(brier_score_loss(yt, yp)) if n > 0 else None
    ece = compute_ece(yt, yp, n_bins=n_bins) if n > 0 else None

    return {
        "n": n,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "auroc": auroc,
        "auprc": auprc,
        "brier_score": brier,
        "ece_10_bins": ece,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
    }


class FrozenEnsembleRunner:
    """Loads frozen v4 artifacts from `wilson_artifacts/` strictly for read-only inference."""

    def __init__(self, artifact_dir: Optional[str] = None):
        self.artifact_dir = artifact_dir or os.path.join(ROOT_DIR, "wilson_artifacts")
        self.preprocessor = joblib.load(os.path.join(self.artifact_dir, "preprocessor.joblib"))
        if not hasattr(self.preprocessor, "_name_to_fitted_passthrough"):
            self.preprocessor._name_to_fitted_passthrough = {}
        self.xgb = joblib.load(os.path.join(self.artifact_dir, "xgb.joblib"))
        self.logreg = joblib.load(os.path.join(self.artifact_dir, "logreg_base.joblib"))
        self.rf = joblib.load(os.path.join(self.artifact_dir, "rf.joblib"))
        self.svm = joblib.load(os.path.join(self.artifact_dir, "svm.joblib"))
        self.meta_model = joblib.load(os.path.join(self.artifact_dir, "meta_model.joblib"))
        self.calibrator = joblib.load(os.path.join(self.artifact_dir, "calibrator.joblib"))

    def predict_batch(self, feature_dicts: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        df = pd.DataFrame(feature_dicts, columns=CANONICAL_ML_COLUMNS)
        X = self.preprocessor.transform(df)
        p_xgb = self.xgb.predict_proba(X)[:, 1]
        p_log = self.logreg.predict_proba(X)[:, 1]
        p_rf = self.rf.predict_proba(X)[:, 1]
        p_svm = self.svm.predict_proba(X)[:, 1]
        stacked = np.column_stack([p_xgb, p_log, p_rf, p_svm])
        p_raw_meta = self.meta_model.predict_proba(stacked)[:, 1]
        p_calib = self.calibrator.predict_proba(stacked)[:, 1]
        return p_calib, p_raw_meta, {
            "xgb": p_xgb,
            "logreg": p_log,
            "rf": p_rf,
            "svm": p_svm,
        }


def _compute_combined_diagnostic_signal(
    ml_prob: float,
    leipzig_score: int,
    korman_dual_positive: bool,
    alf_triggered: bool,
    safety_override_applied: bool,
) -> Tuple[float, int]:
    """
    Combines raw ML probability with Phase 1 Leipzig + Phase 2 Safety signals.
    For Wilson disease diagnostic classification:
      - Leipzig >= 4 or Dual Korman positive establishes/strongly indicates Wilsonian etiology.
      - Note: Non-Wilsonian ALF (e.g. acetaminophen with Leipzig <= 1, Korman negative) still
        receives an emergency triage override in `safe_response_envelope`, without forcing a
        false Wilson-positive etiology diagnosis when diagnostic markers are absent.
    """
    if leipzig_score >= 4 or korman_dual_positive:
        comb_prob = max(ml_prob, 0.90 if (leipzig_score >= 4 and korman_dual_positive) else 0.85)
        comb_pred = 1
    elif alf_triggered and leipzig_score >= 2:
        comb_prob = max(ml_prob, 0.80)
        comb_pred = 1
    else:
        comb_prob = ml_prob
        comb_pred = int(ml_prob >= 0.50 or (safety_override_applied and leipzig_score >= 2))
    return float(comb_prob), int(comb_pred)


def run_vignette_validation(
    vignettes_path: Optional[str] = None,
    artifact_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluates raw ML vs. ML + Phase 1 Leipzig + Phase 2 Safety across differential vignettes."""
    path = vignettes_path or os.path.join(ROOT_DIR, "clinical_benchmarks", "us_differential_vignettes.json")
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    vignettes = payload["vignettes"]
    cfg = load_clinical_thresholds()
    runner = FrozenEnsembleRunner(artifact_dir=artifact_dir)

    schemas = [PatientClinicalSchema.from_legacy_dict(v["patient_data"], thresholds=cfg) for v in vignettes]
    ml_feature_dicts = [s.to_ml_feature_dict() for s in schemas]
    ml_probs, raw_meta_probs, base_probs = runner.predict_batch(ml_feature_dicts)

    records: List[Dict[str, Any]] = []
    for idx, v in enumerate(vignettes):
        schema = schemas[idx]
        ml_p = float(ml_probs[idx])
        leipzig_res = evaluate_leipzig_score(schema, thresholds=cfg)
        safety_res = evaluate_clinical_safety(
            schema,
            leipzig_result=leipzig_res,
            ml_probability=ml_p,
            thresholds=cfg,
        )

        comb_prob, comb_pred = _compute_combined_diagnostic_signal(
            ml_prob=ml_p,
            leipzig_score=leipzig_res.confirmed_leipzig_score,
            korman_dual_positive=safety_res.alf_assessment.korman_dual_positive,
            alf_triggered=safety_res.alf_assessment.alf_triggered,
            safety_override_applied=safety_res.safe_response_envelope.override_applied,
        )

        completeness_bucket = "<50%" if leipzig_res.completeness_ratio < 0.5 else ">=50%"
        fired_alert_ids = [a.alert_id for a in safety_res.alerts]
        expected_triggers = v.get("expected_safety_triggers", [])
        triggers_matched = all(t in fired_alert_ids for t in expected_triggers)

        records.append(
            {
                "vignette_id": v["vignette_id"],
                "title": v["title"],
                "differential_category": v["differential_category"],
                "true_label": int(v["true_label"]),
                "age_bracket": v["age_bracket"],
                "clinical_phenotype": v["clinical_phenotype"],
                "biological_sex": v["biological_sex"],
                "data_completeness": completeness_bucket,
                "completeness_ratio": leipzig_res.completeness_ratio,
                "ml_prob": ml_p,
                "raw_meta_prob": float(raw_meta_probs[idx]),
                "ml_pred": int(ml_p >= 0.50),
                "confirmed_leipzig_score": leipzig_res.confirmed_leipzig_score,
                "unassessed_domains": leipzig_res.unassessed_domains,
                "combined_prob": comb_prob,
                "combined_pred": comb_pred,
                "effective_risk_tier": safety_res.safe_response_envelope.effective_risk_tier,
                "override_applied": safety_res.safe_response_envelope.override_applied,
                "fired_alert_ids": fired_alert_ids,
                "expected_safety_triggers": expected_triggers,
                "expected_triggers_matched": triggers_matched,
            }
        )

    y_true = [r["true_label"] for r in records]
    ml_metrics = compute_classification_and_calibration_metrics(
        y_true,
        [r["ml_prob"] for r in records],
        [r["ml_pred"] for r in records],
    )
    combined_metrics = compute_classification_and_calibration_metrics(
        y_true,
        [r["combined_prob"] for r in records],
        [r["combined_pred"] for r in records],
    )

    # Subgroup stratification for both raw ML and combined system
    subgroup_axes = ["age_bracket", "clinical_phenotype", "biological_sex", "data_completeness"]
    subgroups: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for axis in subgroup_axes:
        subgroups[axis] = {}
        buckets = sorted({r[axis] for r in records})
        for b in buckets:
            sub_recs = [r for r in records if r[axis] == b]
            sub_y = [r["true_label"] for r in sub_recs]
            subgroups[axis][b] = {
                "raw_ml": compute_classification_and_calibration_metrics(
                    sub_y,
                    [r["ml_prob"] for r in sub_recs],
                    [r["ml_pred"] for r in sub_recs],
                ),
                "combined_system": compute_classification_and_calibration_metrics(
                    sub_y,
                    [r["combined_prob"] for r in sub_recs],
                    [r["combined_pred"] for r in sub_recs],
                ),
            }

    safety_cases = [r for r in records if r["expected_safety_triggers"]]
    safety_trigger_recall = (
        sum(1 for r in safety_cases if r["expected_triggers_matched"]) / len(safety_cases)
        if safety_cases
        else 1.0
    )

    return {
        "benchmark_id": payload.get("benchmark_id"),
        "n_vignettes": len(records),
        "raw_ml_metrics": ml_metrics,
        "combined_system_metrics": combined_metrics,
        "safety_trigger_recall": float(safety_trigger_recall),
        "subgroups": subgroups,
        "per_case_results": records,
    }


def run_synthetic_v2_baseline_audit(
    csv_path: Optional[str] = None,
    sample_size: int = 5000,
    artifact_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluates frozen v4 artifacts on a stratified sample of Wilson_disease_dataset_v2.csv."""
    path = csv_path or os.path.join(ROOT_DIR, "Wilson_disease_dataset_v2.csv")
    df = pd.read_csv(path)
    if sample_size and len(df) > sample_size:
        df = df.groupby("Is_Wilson_Disease", group_keys=False).apply(
            lambda g: g.sample(n=int(sample_size * len(g) / len(df)), random_state=42)
        ).reset_index(drop=True)
    runner = FrozenEnsembleRunner(artifact_dir=artifact_dir)
    df_feat = df[CANONICAL_ML_COLUMNS].copy()
    if "Alcohol Use" in df_feat.columns:
        df_feat["Alcohol Use"] = df_feat["Alcohol Use"].astype(str)
    X = runner.preprocessor.transform(df_feat)
    stacked = np.column_stack([
        runner.xgb.predict_proba(X)[:, 1],
        runner.logreg.predict_proba(X)[:, 1],
        runner.rf.predict_proba(X)[:, 1],
        runner.svm.predict_proba(X)[:, 1],
    ])
    p_calib = runner.calibrator.predict_proba(stacked)[:, 1]
    y_true = df["Is_Wilson_Disease"].astype(int).to_numpy()
    return compute_classification_and_calibration_metrics(y_true, p_calib)


if __name__ == "__main__":
    summary = run_vignette_validation()
    v2_summary = run_synthetic_v2_baseline_audit()
    print("=== US DIFFERENTIAL VIGNETTES VALIDATION ===")
    print("Raw ML Metrics:", json.dumps(summary["raw_ml_metrics"], indent=2))
    print("Combined System Metrics:", json.dumps(summary["combined_system_metrics"], indent=2))
    print("Safety Trigger Recall:", summary["safety_trigger_recall"])
    print("Subgroups:", json.dumps(summary["subgroups"], indent=2))
    print("\nPer-Case Misclassifications / Overrides:")
    for r in summary["per_case_results"]:
        if r["ml_pred"] != r["true_label"] or r["combined_pred"] != r["true_label"] or r["override_applied"]:
            print(
                f"  {r['vignette_id']} (true={r['true_label']}): ml_prob={r['ml_prob']:.4f} (pred={r['ml_pred']}), "
                f"leipzig={r['confirmed_leipzig_score']}, comb_prob={r['combined_prob']:.4f} (pred={r['combined_pred']}), "
                f"tier={r['effective_risk_tier']}, override={r['override_applied']}"
            )
    print("\n=== SYNTHETIC V2 SAMPLE (N=5000) FROZEN V4 METRICS ===")
    print(json.dumps(v2_summary, indent=2))
