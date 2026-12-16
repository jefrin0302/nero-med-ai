"""
clinical_evaluation.py

Centralized Clinical Interpretation & Evaluation Layer for NeuroMed AI.
Provides:
1. Patient-specific clinical parameter table with exact reference ranges and calculated statuses.
2. Dynamic Leipzig criteria breakdown calculated strictly from patient values (no false/hardcoded points).
3. Risk-stratified physician next steps (no automatic chelation for low-risk patients).
4. Separation of ML statistical predictions from clinical decision support.
"""

from typing import Dict, Any, List, Optional

from clinical_schema import (
    ClinicalStatus,
    PatientClinicalSchema,
    evaluate_leipzig_score,
    load_clinical_thresholds,
)


def evaluate_clinical_parameters(patient_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Evaluates each recorded clinical indicator against medical reference ranges,
    determining status badges dynamically from the actual measured value.
    """
    cfg = load_clinical_thresholds()
    ranges = cfg["reference_ranges"]

    table = []

    # Map of ordered keys with formatting & evaluation logic
    keys = list(patient_dict.keys())

    for key in keys:
        raw_val = patient_dict[key]
        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
            continue
        clean_name = key.replace("_", " ").title()

        # Handle demographic/non-biochemical fields
        if key == "Age":
            table.append({
                "label": "Age",
                "raw_key": key,
                "formatted_value": f"{int(float(raw_val))} years",
                "reference_boundary": "Patient Demographic",
                "badge_class": "eval-neutral",
                "badge_text": f"Age {int(float(raw_val))}"
            })
            continue

        if key == "Sex":
            table.append({
                "label": "Sex",
                "raw_key": key,
                "formatted_value": str(raw_val).title(),
                "reference_boundary": "Patient Demographic",
                "badge_class": "eval-neutral",
                "badge_text": "Recorded"
            })
            continue

        if key == "Region":
            table.append({
                "label": "Geographic Region",
                "raw_key": key,
                "formatted_value": str(raw_val).title(),
                "reference_boundary": "Demographic Metric",
                "badge_class": "eval-neutral",
                "badge_text": "Recorded"
            })
            continue

        if key == "Socioeconomic Status":
            table.append({
                "label": "Socioeconomic Status",
                "raw_key": key,
                "formatted_value": str(raw_val).title(),
                "reference_boundary": "Demographic Metric",
                "badge_class": "eval-neutral",
                "badge_text": "Recorded"
            })
            continue

        if key == "Alcohol Use":
            table.append({
                "label": "Alcohol Use",
                "raw_key": key,
                "formatted_value": str(raw_val).title(),
                "reference_boundary": "Clinical History",
                "badge_class": "eval-neutral",
                "badge_text": "Recorded"
            })
            continue

        if key == "BMI":
            try:
                bmi_val = float(raw_val)
                r_bmi = ranges["bmi"]
                if bmi_val < r_bmi["underweight_lt"]:
                    b_cls, b_txt = "eval-abnormal-low", f"Underweight (<{r_bmi['underweight_lt']})"
                elif r_bmi["normal_min"] <= bmi_val <= r_bmi["normal_max"]:
                    b_cls, b_txt = "eval-normal", f"Normal ({r_bmi['normal_min']}–{r_bmi['normal_max']})"
                elif r_bmi["overweight_min"] <= bmi_val <= r_bmi["overweight_max"]:
                    b_cls, b_txt = "eval-abnormal-low", f"Overweight ({r_bmi['overweight_min']}–{r_bmi['overweight_max']})"
                else:
                    b_cls, b_txt = "eval-abnormal-high", f"Obese (≥{r_bmi['obese_gte']})"
                table.append({
                    "label": r_bmi["label"],
                    "raw_key": key,
                    "formatted_value": f"{bmi_val:.2f} kg/m²",
                    "reference_boundary": f"{r_bmi['normal_min']} – {r_bmi['normal_max']} kg/m²",
                    "badge_class": b_cls,
                    "badge_text": b_txt
                })
            except (ValueError, TypeError):
                pass
            continue

        # --- BIOCHEMICAL & CLINICAL MARKERS ---

        # 1. Ceruloplasmin
        if "ceruloplasmin" in key.lower():
            try:
                c_val = float(raw_val)
                r_cp = ranges["ceruloplasmin"]
                if c_val < r_cp["severe_low_lt"]:
                    b_cls, b_txt = "eval-abnormal-high", f"Abnormally Low (<{r_cp['severe_low_lt']} mg/dL)"
                elif r_cp["borderline_low_min"] <= c_val < r_cp["normal_min"]:
                    b_cls, b_txt = "eval-abnormal-low", f"Borderline Low ({r_cp['borderline_low_min']}–{r_cp['normal_min']} mg/dL)"
                elif r_cp["normal_min"] <= c_val <= r_cp["normal_max"]:
                    b_cls, b_txt = "eval-normal", f"Normal ({r_cp['normal_min']}–{r_cp['normal_max']} mg/dL)"
                else:
                    b_cls, b_txt = "eval-neutral", f"Elevated (>{r_cp['normal_max']} mg/dL)"
                table.append({
                    "label": r_cp["label"],
                    "raw_key": key,
                    "formatted_value": f"{c_val:.2f} mg/dL",
                    "reference_boundary": f"{r_cp['normal_min']} – {r_cp['normal_max']} mg/dL",
                    "badge_class": b_cls,
                    "badge_text": b_txt
                })
            except (ValueError, TypeError):
                pass
            continue

        # 2. Total Serum Copper
        if key == "Copper in Blood Serum":
            try:
                cu_b = float(raw_val)
                r_cu = ranges["total_serum_copper"]
                if cu_b > r_cu["elevated_gt"]:
                    b_cls, b_txt = "eval-abnormal-high", f"Elevated (>{r_cu['elevated_gt']} µg/dL)"
                elif cu_b < r_cu["low_lt"]:
                    b_cls, b_txt = "eval-abnormal-low", f"Low (<{r_cu['low_lt']} µg/dL)"
                else:
                    b_cls, b_txt = "eval-normal", f"Normal ({r_cu['normal_min']}–{r_cu['normal_max']} µg/dL)"
                table.append({
                    "label": r_cu["label"],
                    "raw_key": key,
                    "formatted_value": f"{cu_b:.2f} µg/dL",
                    "reference_boundary": f"{r_cu['normal_min']} – {r_cu['normal_max']} µg/dL",
                    "badge_class": b_cls,
                    "badge_text": b_txt
                })
            except (ValueError, TypeError):
                pass
            continue

        # 3. Free Copper in Blood Serum
        if "free copper" in key.lower():
            try:
                f_cu = float(raw_val)
                r_fcu = ranges["free_serum_copper"]
                if f_cu > r_fcu["elevated_gt"]:
                    b_cls, b_txt = "eval-abnormal-high", f"Elevated Free Copper (>{r_fcu['elevated_gt']} µg/dL)"
                else:
                    b_cls, b_txt = "eval-normal", f"Within Limit (<{r_fcu['elevated_gt']} µg/dL)"
                table.append({
                    "label": "Free (Non-Ceruloplasmin) Copper",
                    "raw_key": key,
                    "formatted_value": f"{f_cu:.2f} µg/dL",
                    "reference_boundary": f"< {r_fcu['elevated_gt']} µg/dL",
                    "badge_class": b_cls,
                    "badge_text": b_txt
                })
            except (ValueError, TypeError):
                pass
            continue

        # 4. Copper in Urine (24h Urinary Copper)
        if "copper in urine" in key.lower() or "urinary" in key.lower():
            try:
                u_cu = float(raw_val)
                r_ucu = ranges["urinary_copper_24h"]
                if u_cu > r_ucu["marked_gt"]:
                    b_cls, b_txt = "eval-abnormal-high", f"Pathologically Elevated (>{r_ucu['marked_gt']} µg/24h)"
                elif r_ucu["intermediate_min"] <= u_cu <= r_ucu["intermediate_max"]:
                    b_cls, b_txt = "eval-abnormal-low", f"Intermediate Elevation ({r_ucu['intermediate_min']}–{r_ucu['intermediate_max']} µg/24h)"
                else:
                    b_cls, b_txt = "eval-normal", f"Normal (<{r_ucu['normal_lt']} µg/24h)"
                table.append({
                    "label": r_ucu["label"],
                    "raw_key": key,
                    "formatted_value": f"{u_cu:.2f} µg/24h",
                    "reference_boundary": f"< {r_ucu['normal_lt']} µg/24h",
                    "badge_class": b_cls,
                    "badge_text": b_txt
                })
            except (ValueError, TypeError):
                pass
            continue

        # 5. ALT (Alanine Aminotransferase)
        if key == "ALT":
            try:
                alt = float(raw_val)
                r_alt = ranges["alt"]
                if alt > r_alt["normal_max"]:
                    b_cls, b_txt = "eval-abnormal-high", f"Elevated Transaminase (>{r_alt['normal_max']} U/L)"
                else:
                    b_cls, b_txt = "eval-normal", f"Normal (≤{r_alt['normal_max']} U/L)"
                table.append({
                    "label": r_alt["label"],
                    "raw_key": key,
                    "formatted_value": f"{alt:.2f} U/L",
                    "reference_boundary": f"< {r_alt['normal_max']} U/L",
                    "badge_class": b_cls,
                    "badge_text": b_txt
                })
            except (ValueError, TypeError):
                pass
            continue

        # 6. AST (Aspartate Aminotransferase)
        if key == "AST":
            try:
                ast = float(raw_val)
                r_ast = ranges["ast"]
                if ast > r_ast["normal_max"]:
                    b_cls, b_txt = "eval-abnormal-high", f"Elevated Transaminase (>{r_ast['normal_max']} U/L)"
                else:
                    b_cls, b_txt = "eval-normal", f"Normal (≤{r_ast['normal_max']} U/L)"
                table.append({
                    "label": r_ast["label"],
                    "raw_key": key,
                    "formatted_value": f"{ast:.2f} U/L",
                    "reference_boundary": f"< {r_ast['normal_max']} U/L",
                    "badge_class": b_cls,
                    "badge_text": b_txt
                })
            except (ValueError, TypeError):
                pass
            continue

        # 7. Total Bilirubin (Item 3 Fix)
        if "bilirubin" in key.lower():
            try:
                bili = float(raw_val)
                r_bili = ranges["total_bilirubin"]
                if bili > r_bili["normal_max"]:
                    b_cls, b_txt = "eval-abnormal-high", f"Elevated Bilirubin (>{r_bili['normal_max']} mg/dL)"
                elif bili < r_bili["normal_min"]:
                    b_cls, b_txt = "eval-abnormal-low", f"Low Bilirubin (<{r_bili['normal_min']} mg/dL)"
                else:
                    b_cls, b_txt = "eval-normal", f"Normal ({r_bili['normal_min']}–{r_bili['normal_max']} mg/dL)"
                table.append({
                    "label": r_bili["label"],
                    "raw_key": key,
                    "formatted_value": f"{bili:.2f} mg/dL",
                    "reference_boundary": f"{r_bili['normal_min']} – {r_bili['normal_max']} mg/dL",
                    "badge_class": b_cls,
                    "badge_text": b_txt
                })
            except (ValueError, TypeError):
                pass
            continue

        # 8. Albumin (Item 4 Fix)
        if "albumin" in key.lower():
            try:
                alb = float(raw_val)
                r_alb = ranges["albumin"]
                if alb < r_alb["normal_min"]:
                    b_cls, b_txt = "eval-abnormal-low", f"Low Albumin (<{r_alb['normal_min']} g/dL)"
                elif alb > r_alb["normal_max"]:
                    b_cls, b_txt = "eval-abnormal-high", f"Elevated Albumin (>{r_alb['normal_max']} g/dL)"
                else:
                    b_cls, b_txt = "eval-normal", f"Normal ({r_alb['normal_min']}–{r_alb['normal_max']} g/dL)"
                table.append({
                    "label": r_alb["label"],
                    "raw_key": key,
                    "formatted_value": f"{alb:.2f} g/dL",
                    "reference_boundary": f"{r_alb['normal_min']} – {r_alb['normal_max']} g/dL",
                    "badge_class": b_cls,
                    "badge_text": b_txt
                })
            except (ValueError, TypeError):
                pass
            continue

        # 9. Alkaline Phosphatase (ALP)
        if "alkaline phosphatase" in key.lower() or key == "Alkaline Phosphatase (ALP)":
            try:
                alp = float(raw_val)
                r_alp = ranges["alkaline_phosphatase_alp"]
                if alp > r_alp["normal_max"]:
                    b_cls, b_txt = "eval-abnormal-high", f"Elevated ALP (>{r_alp['normal_max']} U/L)"
                elif alp < r_alp["normal_min"]:
                    b_cls, b_txt = "eval-abnormal-low", f"Low ALP (<{r_alp['normal_min']} U/L)"
                else:
                    b_cls, b_txt = "eval-normal", f"Normal ({r_alp['normal_min']}–{r_alp['normal_max']} U/L)"
                table.append({
                    "label": r_alp["label"],
                    "raw_key": key,
                    "formatted_value": f"{alp:.2f} U/L",
                    "reference_boundary": f"{r_alp['normal_min']} – {r_alp['normal_max']} U/L",
                    "badge_class": b_cls,
                    "badge_text": b_txt
                })
            except (ValueError, TypeError):
                pass
            continue

        # 10. Prothrombin Time / INR (Item 13 Fix)
        if "prothrombin" in key.lower() or "inr" in key.lower():
            try:
                inr = float(raw_val)
                r_inr = ranges["prothrombin_time_inr"]
                if inr > r_inr["normal_max"]:
                    b_cls, b_txt = "eval-abnormal-high", f"Prolonged Coagulation (>{r_inr['normal_max']})"
                elif inr < r_inr["normal_min"]:
                    b_cls, b_txt = "eval-neutral", f"Shortened (<{r_inr['normal_min']})"
                else:
                    b_cls, b_txt = "eval-normal", f"Normal ({r_inr['normal_min']}–{r_inr['normal_max']})"
                table.append({
                    "label": r_inr["label"],
                    "raw_key": key,
                    "formatted_value": f"{inr:.2f}",
                    "reference_boundary": f"{r_inr['normal_min']} – {r_inr['normal_max']}",
                    "badge_class": b_cls,
                    "badge_text": b_txt
                })
            except (ValueError, TypeError):
                pass
            continue

        # 11. Gamma-Glutamyl Transferase (GGT) (Item 14 Fix)
        if "ggt" in key.lower() or "gamma-glutamyl" in key.lower():
            try:
                ggt = float(raw_val)
                r_ggt = ranges["gamma_glutamyl_transferase_ggt"]
                if ggt > r_ggt["normal_max"]:
                    b_cls, b_txt = "eval-abnormal-high", f"Elevated GGT (>{r_ggt['normal_max']} U/L)"
                else:
                    b_cls, b_txt = "eval-normal", f"Normal (≤{r_ggt['normal_max']} U/L)"
                table.append({
                    "label": r_ggt["label"],
                    "raw_key": key,
                    "formatted_value": f"{ggt:.2f} U/L",
                    "reference_boundary": f"< {r_ggt['normal_max']} U/L",
                    "badge_class": b_cls,
                    "badge_text": b_txt
                })
            except (ValueError, TypeError):
                pass
            continue

        # 12. Kayser-Fleischer Rings (Item 5 Fix)
        if "kayser" in key.lower() or "kf" in key.lower():
            try:
                k_val = int(float(raw_val))
                if k_val == 1:
                    fmt_v = "Present (Observed)"
                    b_cls, b_txt = "eval-abnormal-high", "KF Rings Present"
                else:
                    fmt_v = "Absent (Not Observed)"
                    b_cls, b_txt = "eval-normal", "Absent / Normal"
            except (ValueError, TypeError):
                fmt_v = str(raw_val)
                b_cls, b_txt = "eval-neutral", "Recorded"
            table.append({
                "label": "Kayser-Fleischer (KF) Rings",
                "raw_key": key,
                "formatted_value": fmt_v,
                "reference_boundary": "Absent (Negative)",
                "badge_class": b_cls,
                "badge_text": b_txt
            })
            continue

        # 13. Neurological Symptoms Score
        if "neurological" in key.lower():
            try:
                n_val = float(raw_val)
                table.append({
                    "label": "Neurological Symptoms Score",
                    "raw_key": key,
                    "formatted_value": f"{n_val:.1f}",
                    "reference_boundary": "Documented Clinical Score",
                    "badge_class": "eval-neutral",
                    "badge_text": f"Score: {n_val:.1f} — Documented"
                })
            except (ValueError, TypeError):
                pass
            continue

        # 14. Psychiatric Symptoms (Item 10 Fix)
        if "psychiatric" in key.lower():
            try:
                p_val = int(float(raw_val))
                if p_val == 1:
                    fmt_v = "Present (Documented)"
                    b_cls, b_txt = "eval-abnormal-low", "Symptoms Documented"
                else:
                    fmt_v = "Absent (None Documented)"
                    b_cls, b_txt = "eval-normal", "None Documented"
            except (ValueError, TypeError):
                fmt_v = str(raw_val)
                b_cls, b_txt = "eval-neutral", "Recorded"
            table.append({
                "label": "Psychiatric Symptoms",
                "raw_key": key,
                "formatted_value": fmt_v,
                "reference_boundary": "Absent (None Reported)",
                "badge_class": b_cls,
                "badge_text": b_txt
            })
            continue

        # 15. Cognitive Function Score (Item 9 Fix)
        if "cognitive" in key.lower():
            try:
                cg_val = float(raw_val)
                table.append({
                    "label": "Cognitive Function Score",
                    "raw_key": key,
                    "formatted_value": f"{cg_val:.1f} / 100",
                    "reference_boundary": "Assessment Scale (30 – 100)",
                    "badge_class": "eval-neutral",
                    "badge_text": f"Score: {cg_val:.1f}/100 Documented"
                })
            except (ValueError, TypeError):
                pass
            continue

        # 16. Family History (Item 7 Fix)
        if "family" in key.lower():
            try:
                f_val = int(float(raw_val))
                if f_val == 1:
                    fmt_v = "Positive (Reported in Relative)"
                    b_cls, b_txt = "eval-abnormal-low", "Positive Family History"
                else:
                    fmt_v = "Negative (No Known History)"
                    b_cls, b_txt = "eval-normal", "No Family History Reported"
            except (ValueError, TypeError):
                fmt_v = str(raw_val)
                b_cls, b_txt = "eval-neutral", "Recorded"
            table.append({
                "label": "Family History of Wilson Disease",
                "raw_key": key,
                "formatted_value": fmt_v,
                "reference_boundary": "No Known History",
                "badge_class": b_cls,
                "badge_text": b_txt
            })
            continue

        # 17. ATP7B Gene Mutation (Item 6 Fix)
        if "gene" in key.lower() or "atp7b" in key.lower() or "atb7b" in key.lower():
            try:
                g_val = int(float(raw_val))
                if g_val == 1:
                    fmt_v = "Mutation Present (Positive)"
                    b_cls, b_txt = "eval-abnormal-high", "Pathogenic Mutation Present"
                else:
                    fmt_v = "Mutation Absent (Normal)"
                    b_cls, b_txt = "eval-normal", "Mutation Absent"
            except (ValueError, TypeError):
                fmt_v = str(raw_val)
                b_cls, b_txt = "eval-neutral", "Recorded"
            table.append({
                "label": "ATP7B Gene Mutation Analysis",
                "raw_key": key,
                "formatted_value": fmt_v,
                "reference_boundary": "Mutation Absent (Wild Type)",
                "badge_class": b_cls,
                "badge_text": b_txt
            })
            continue

        # Fallback for any unmapped key
        table.append({
            "label": clean_name,
            "raw_key": key,
            "formatted_value": str(raw_val),
            "reference_boundary": "Clinical Metric",
            "badge_class": "eval-neutral",
            "badge_text": "Recorded"
        })

    return table


def calculate_patient_leipzig_breakdown(patient_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calculates complete 7-domain EASL/AASLD Leipzig criteria contribution strictly
    from the tri-state Pydantic PatientClinicalSchema and externalized YAML thresholds.
    Never fabricates normal values for missing/UNASSESSED fields.
    """
    cfg = load_clinical_thresholds()
    patient = PatientClinicalSchema.from_legacy_dict(patient_dict, thresholds=cfg)
    result = evaluate_leipzig_score(patient, thresholds=cfg)

    criteria_list = []
    unassessed_list = []

    for dom_id, dom_eval in result.domain_breakdown.items():
        if dom_eval.status == ClinicalStatus.UNASSESSED:
            unassessed_list.append(f"{dom_eval.display_name}: {dom_eval.rationale} (0 pts)")
        else:
            criteria_list.append({
                "domain_id": dom_id,
                "name": dom_eval.display_name,
                "points": dom_eval.points,
                "note": dom_eval.rationale,
                "satisfied": dom_eval.status == ClinicalStatus.PRESENT and dom_eval.points > 0,
                "status": dom_eval.status.value,
                "warnings": dom_eval.warnings,
            })

    total_score = result.confirmed_leipzig_score
    pts_word = "1 point" if total_score == 1 else f"{total_score} points"
    if result.diagnostic_category == "ESTABLISHED_HIGHLY_LIKELY":
        interpretation = (
            f"Confirmed Leipzig score from assessed domains: {pts_word}. "
            "This contribution is separate from the machine-learning predicted probability. "
            "In formal EASL/AASLD clinical practice guidelines, an official total Leipzig score of ≥ 4 indicates established Wilson Disease; "
            "definitive evaluation requires complete clinical and laboratory confirmation by a hepatologist or neurologist."
        )
    elif result.diagnostic_category == "PROBABLE":
        interpretation = (
            f"Confirmed Leipzig score from assessed domains: {pts_word} "
            f"(potential range [{result.possible_min_score}, {result.possible_max_score}] pending unassessed domains). "
            "This contribution is separate from the machine-learning predicted probability. "
            "In formal guidelines, a score of 2–3 indicates probable Wilson Disease. "
            "Further specialist investigations (e.g., repeat urinary copper, ophthalmic slit-lamp exam, brain MRI, ACMG ATP7B sequencing, or liver biopsy) are indicated."
        )
    else:
        interpretation = (
            f"Confirmed Leipzig score from assessed domains: {pts_word} "
            f"(potential range [{result.possible_min_score}, {result.possible_max_score}] pending unassessed domains). "
            "This contribution is separate from the machine-learning predicted probability. "
            "Clinical vigilance remains recommended if unexplained symptoms persist or unassessed domains remain."
        )

    return {
        "criteria_list": criteria_list,
        "unassessed_list": unassessed_list,
        "total_score": total_score,
        "confirmed_leipzig_score": result.confirmed_leipzig_score,
        "unassessed_domains": result.unassessed_domains,
        "assessed_domains": result.assessed_domains,
        "diagnostic_category": result.diagnostic_category,
        "diagnostic_label": result.diagnostic_label,
        "possible_min_score": result.possible_min_score,
        "possible_max_score": result.possible_max_score,
        "completeness_ratio": result.completeness_ratio,
        "domain_breakdown": {k: v.model_dump(mode="json") for k, v in result.domain_breakdown.items()},
        "warnings": result.warnings,
        "thresholds_metadata": result.thresholds_metadata,
        "interpretation": interpretation,
    }


def generate_physician_next_steps(pred: int, probability: float, patient_dict: Dict[str, Any], leipzig_score: int) -> List[str]:
    """
    Generates personalized physician next steps based on predicted risk category
    and patient-specific clinical findings.
    NEVER recommends chelation therapy for low-risk predictions.
    """
    cfg = load_clinical_thresholds()
    prob_cutoff = float(cfg["ml_risk_stratification"]["high_risk_probability_gte"])
    is_high_risk = (pred == 1) or (probability >= prob_cutoff)

    if is_high_risk:
        steps = [
            "Arrange urgent clinical referral to a hepatologist, gastroenterologist, or neurologist for comprehensive in-person diagnostic evaluation.",
            "Perform formal ophthalmic slit-lamp examination by an eye specialist to evaluate for Kayser-Fleischer rings and sunflower cataracts.",
            "Obtain confirmatory 24-hour urinary copper re-test and non-ceruloplasmin-bound (free) serum copper determination.",
            "Offer genetic counseling and cascade testing for first-degree family members (siblings and children).",
            "Perform multidisciplinary clinical and laboratory work-up before initiating any de-coppering or chelation therapy (e.g., D-Penicillamine, Trientine, or Zinc salts)."
        ]
    else:
        # Low predicted risk
        steps = [
            "Routine clinical follow-up; current biomarkers reflect a low predicted probability for Wilson's disease.",
            "If liver transaminases (ALT/AST) or neurological symptoms are abnormal, investigate alternative hepatic, metabolic, toxic, or neuromuscular etiologies.",
            "Consider ophthalmic slit-lamp examination or 24-hour urinary copper re-collection if clinical suspicion or unexplained hepatic/neurological symptoms persist.",
            "No indication for copper chelation therapy based on this assessment."
        ]

    return steps
