"""
fhir_integration/fhir_r4_mapper.py

Bidirectional USCDI v3 / HL7 FHIR R4 Bundle Mapper for NeuroMed AI.
- Inbound: `fhir_bundle_to_patient_schema(bundle)` parses Patient, Observation,
  Condition, MedicationStatement/MedicationRequest, and DiagnosticReport into
  a strict tri-state `PatientClinicalSchema` (preserving `UNASSESSED` for missing resources).
- Outbound: `build_fhir_risk_assessment(...)` serializes Leipzig + Phase 2 safety +
  optional ML results into valid FHIR R4 `RiskAssessment` and `DetectedIssue` resources.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from clinical_safety import AlertSeverity, ClinicalSafetyResult
from clinical_schema import (
    ClinicalStatus,
    LeipzigEvaluationResult,
    PatientClinicalSchema,
    load_clinical_thresholds,
)
from fhir_integration.unit_converter import (
    convert_to_canonical_unit,
    load_terminology_mappings,
)


def _extract_codings(codeable: Optional[Dict[str, Any]]) -> List[Tuple[str, str, str]]:
    """Returns list of (system, code, display) tuples from a CodeableConcept."""
    if not isinstance(codeable, dict):
        return []
    out: List[Tuple[str, str, str]] = []
    for c in codeable.get("coding", []) or []:
        if isinstance(c, dict):
            out.append(
                (
                    str(c.get("system") or "").strip().lower(),
                    str(c.get("code") or "").strip(),
                    str(c.get("display") or "").strip().lower(),
                )
            )
    return out


def _codeable_text(codeable: Optional[Dict[str, Any]]) -> str:
    if not isinstance(codeable, dict):
        return ""
    parts = [str(codeable.get("text") or "")]
    for _, _, disp in _extract_codings(codeable):
        if disp:
            parts.append(disp)
    return " ".join(parts).strip().lower()


def _parse_age_from_birthdate(birth_date_str: Optional[str], ref_date: Optional[date] = None) -> Optional[float]:
    if not birth_date_str:
        return None
    s = str(birth_date_str).strip()
    today = ref_date or date.today()
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            dt = datetime.strptime(s[: len(fmt.replace("%Y", "2020").replace("%m", "01").replace("%d", "01"))], fmt).date()
            years = (today - dt).days / 365.2425
            return round(max(0.0, years), 1)
        except ValueError:
            continue
    return None


def _parse_binary_from_observation(obs: Dict[str, Any]) -> Optional[str]:
    if "valueBoolean" in obs and obs["valueBoolean"] is not None:
        return "PRESENT" if bool(obs["valueBoolean"]) else "ABSENT"
    if "valueCodeableConcept" in obs:
        txt = _codeable_text(obs["valueCodeableConcept"])
        codes = {c for _, c, _ in _extract_codings(obs["valueCodeableConcept"])}
        if "LA9633-4" in codes or "52101004" in codes or any(k in txt for k in ("present", "positive", "detected", "yes", "observed")):
            return "PRESENT"
        if "LA9634-2" in codes or "260385009" in codes or "260415000" in codes or any(k in txt for k in ("absent", "negative", "not detected", "not observed", "no", "normal")):
            return "ABSENT"
    if "valueString" in obs and obs["valueString"] is not None:
        s = str(obs["valueString"]).strip().lower()
        if any(k in s for k in ("present", "positive", "detected", "yes", "observed")):
            return "PRESENT"
        if any(k in s for k in ("absent", "negative", "not detected", "not observed", "no", "normal")):
            return "ABSENT"
    return None


def _inspect_specimen_quality_notes(resource: Dict[str, Any], legacy_dict: Dict[str, Any], specimen_notes: List[str]) -> None:
    """Checks Observation interpretation, note, and specimen text/codes for pre-analytical flags."""
    texts: List[str] = []
    for interp in resource.get("interpretation", []) or []:
        texts.append(_codeable_text(interp))
        for _, code, _ in _extract_codings(interp):
            texts.append(code.lower())
    for note in resource.get("note", []) or []:
        if isinstance(note, dict) and note.get("text"):
            texts.append(str(note["text"]).lower())
    spec = resource.get("specimen")
    if isinstance(spec, dict) and spec.get("display"):
        texts.append(str(spec["display"]).lower())
    combined = " ".join(texts)
    if not combined.strip():
        return

    if any(k in combined for k in ("hemoly", "hem")):
        legacy_dict["hemolyzed_sample"] = "PRESENT"
        specimen_notes.append("hemolyzed_sample")
    if any(k in combined for k in ("lipem", "lip")):
        legacy_dict["lipemic_sample"] = "PRESENT"
        specimen_notes.append("lipemic_sample")
    if any(k in combined for k in ("icter", "ict")):
        legacy_dict["icteric_sample"] = "PRESENT"
        specimen_notes.append("icteric_sample")
    if any(k in combined for k in ("non-trace", "non trace", "standard tube", "not trace-element-free")):
        legacy_dict["non_trace_element_free_tube"] = "PRESENT"
        specimen_notes.append("non_trace_element_free_tube")
    if any(k in combined for k in ("incomplete 24", "incomplete collection", "spot urine", "short collection")):
        legacy_dict["incomplete_24h_urine_collection"] = "PRESENT"
        specimen_notes.append("incomplete_24h_urine_collection")


def _parse_acmg_tier_text_or_code(val_str: str, codes: Set[str], acmg_answer_codes: Dict[str, str]) -> Optional[str]:
    for c in codes:
        if c in acmg_answer_codes:
            return acmg_answer_codes[c]
    s = val_str.lower()
    if "likely pathogenic" in s:
        return "LP"
    if "pathogenic" in s:
        return "P"
    if "uncertain" in s or "vus" in s:
        return "VUS"
    if "likely benign" in s:
        return "LB"
    if "benign" in s:
        return "B"
    if any(k in s for k in ("wild type", "wild-type", "negative", "no mutation", "none")):
        return "NONE"
    return None


def _match_rxnorm_or_term(med_resource: Dict[str, Any], rxnorm_cfg: Dict[str, Any]) -> Optional[str]:
    med_cc = med_resource.get("medicationCodeableConcept")
    codings = _extract_codings(med_cc)
    codes = {c for _, c, _ in codings}
    text = _codeable_text(med_cc)
    for reg_key, spec in rxnorm_cfg.items():
        if codes & set(spec.get("codes", [])):
            return reg_key
        if any(term in text for term in spec.get("terms", [])):
            return reg_key
    return None


def fhir_bundle_to_patient_schema(
    bundle: Dict[str, Any],
    thresholds: Optional[Dict[str, Any]] = None,
    terminology: Optional[Dict[str, Any]] = None,
    reference_date: Optional[date] = None,
) -> Tuple[PatientClinicalSchema, Dict[str, Any]]:
    """
    Parses an inbound HL7 FHIR R4 Bundle (or resource list) into a tri-state
    `PatientClinicalSchema` and extraction metadata dictionary.
    Any clinical domain not present in the Bundle remains `ClinicalStatus.UNASSESSED`.
    """
    cfg = thresholds or load_clinical_thresholds()
    term = terminology or load_terminology_mappings()
    loinc_cfg = term["loinc_mappings"]
    snomed_cfg = term["snomed_mappings"]
    rxnorm_cfg = term["rxnorm_mappings"]

    # Reverse LOINC index: code -> analyte_key
    loinc_to_key: Dict[str, str] = {}
    for key, spec in loinc_cfg.items():
        for code in spec.get("codes", []):
            loinc_to_key[str(code)] = key

    # Map internal terminology keys to legacy_dict keys understood by PatientClinicalSchema.from_legacy_dict
    analyte_to_legacy_key = {
        "ceruloplasmin_level": "Ceruloplasmin Level",
        "copper_blood_serum": "Copper in Blood Serum",
        "free_copper_blood_serum": "Free Copper in Blood Serum",
        "copper_urine": "Copper in Urine",
        "hepatic_copper_quantitative": "hepatic_copper_quantitative",
        "alt": "ALT",
        "ast": "AST",
        "total_bilirubin": "Total Bilirubin",
        "albumin": "Albumin",
        "alkaline_phosphatase_alp": "Alkaline Phosphatase (ALP)",
        "prothrombin_time_inr": "Prothrombin Time / INR",
        "gamma_glutamyl_transferase_ggt": "Gamma-Glutamyl Transferase (GGT)",
        "wbc_count": "wbc_count",
        "anc": "anc",
        "platelets": "platelets",
        "hemoglobin": "hemoglobin",
        "urine_protein_24h": "urine_protein_24h",
        "serum_zinc": "serum_zinc",
        "urinary_zinc_24h": "urinary_zinc_24h",
        "bmi": "BMI",
    }

    resources: List[Dict[str, Any]] = []
    if isinstance(bundle, dict) and bundle.get("resourceType") == "Bundle":
        for entry in bundle.get("entry", []) or []:
            if isinstance(entry, dict) and isinstance(entry.get("resource"), dict):
                resources.append(entry["resource"])
    elif isinstance(bundle, dict) and "resourceType" in bundle:
        resources.append(bundle)
    elif isinstance(bundle, list):
        resources.extend([r for r in bundle if isinstance(r, dict)])

    legacy_dict: Dict[str, Any] = {}
    metadata: Dict[str, Any] = {
        "patient_id": None,
        "patient_name": None,
        "birth_date": None,
        "mapped_resources": [],
        "unmapped_codes": [],
        "unit_conversions": [],
        "specimen_notes": [],
        "active_medications": [],
    }
    active_regimens: Set[str] = set()
    acmg_alleles: List[str] = []

    for res in resources:
        rtype = res.get("resourceType")
        if not rtype:
            continue

        # --------------------------------------------------------------
        # 1. Patient
        # --------------------------------------------------------------
        if rtype == "Patient":
            metadata["patient_id"] = res.get("id")
            names = res.get("name", []) or []
            if names and isinstance(names[0], dict):
                n0 = names[0]
                if n0.get("text"):
                    metadata["patient_name"] = n0["text"]
                else:
                    given = " ".join(n0.get("given", []) or [])
                    family = n0.get("family") or ""
                    full = f"{given} {family}".strip()
                    if full:
                        metadata["patient_name"] = full
            if res.get("birthDate"):
                metadata["birth_date"] = res["birthDate"]
                age = _parse_age_from_birthdate(res["birthDate"], ref_date=reference_date)
                if age is not None:
                    legacy_dict["Age"] = age
            if res.get("gender"):
                g = str(res["gender"]).strip().lower()
                if g == "male":
                    legacy_dict["Sex"] = "Male"
                elif g == "female":
                    legacy_dict["Sex"] = "Female"
            metadata["mapped_resources"].append("Patient")

        # --------------------------------------------------------------
        # 2. Observation (Labs, Clinical Findings, Genomics)
        # --------------------------------------------------------------
        elif rtype == "Observation":
            if str(res.get("status", "")).lower() in ("entered-in-error", "cancelled"):
                continue
            _inspect_specimen_quality_notes(res, legacy_dict, metadata["specimen_notes"])

            codings = _extract_codings(res.get("code"))
            loinc_codes = [c for sys_u, c, _ in codings if "loinc" in sys_u or c in loinc_to_key]
            matched_key = next((loinc_to_key[c] for c in loinc_codes if c in loinc_to_key), None)

            # Fallback genetic detection by HGNC:779 / ATP7B in code or components
            obs_text = _codeable_text(res.get("code"))
            if matched_key is None and ("atp7b" in obs_text or any("779" in c for _, c, _ in codings)):
                matched_key = "atp7b_genetics"

            if matched_key is None:
                if loinc_codes:
                    metadata["unmapped_codes"].extend(loinc_codes)
                continue

            metadata["mapped_resources"].append(f"Observation:{matched_key}")

            if matched_key in analyte_to_legacy_key:
                vq = res.get("valueQuantity")
                if isinstance(vq, dict) and vq.get("value") is not None:
                    raw_val = float(vq["value"])
                    raw_unit = vq.get("code") or vq.get("unit") or ""
                    conv_val, canon_unit = convert_to_canonical_unit(matched_key, raw_val, raw_unit, mappings=term)
                    target_key = analyte_to_legacy_key[matched_key]

                    # Detect D-penicillamine challenge urinary copper
                    note_txt = " ".join(str(n.get("text", "")) for n in (res.get("note") or []) if isinstance(n, dict)).lower()
                    if matched_key == "copper_urine" and any(k in (obs_text + " " + note_txt) for k in ("challenge", "penicillamine")):
                        target_key = "post_penicillamine_challenge_urinary_copper"

                    legacy_dict[target_key] = conv_val
                    metadata["unit_conversions"].append(
                        {
                            "analyte": matched_key,
                            "raw_value": raw_val,
                            "raw_unit": raw_unit,
                            "canonical_value": conv_val,
                            "canonical_unit": canon_unit,
                        }
                    )

            elif matched_key == "kayser_fleischer_rings":
                parsed = _parse_binary_from_observation(res)
                if parsed is not None:
                    legacy_dict["Kayser-Fleischer Rings"] = parsed
                method_txt = _codeable_text(res.get("method")) + " " + obs_text
                if "slit" in method_txt:
                    legacy_dict["kf_exam_method"] = "SLIT_LAMP"
                elif "bedside" in method_txt or "penlight" in method_txt:
                    legacy_dict["kf_exam_method"] = "BEDSIDE"

            elif matched_key == "rhodanine_stain":
                parsed = _parse_binary_from_observation(res)
                if parsed is not None:
                    legacy_dict["rhodanine_stain"] = parsed

            elif matched_key == "coombs_dat":
                parsed = _parse_binary_from_observation(res)
                # Negative DAT -> coombs_dat_negative = PRESENT
                if parsed == "ABSENT":
                    legacy_dict["coombs_dat_negative"] = "PRESENT"
                elif parsed == "PRESENT":
                    legacy_dict["coombs_dat_negative"] = "ABSENT"

            elif matched_key == "atp7b_genetics":
                acmg_codes = loinc_cfg["atp7b_genetics"]["acmg_answer_codes"]
                # Inspect components first, then top-level value
                components = res.get("component", []) or []
                for comp in components:
                    c_val_cc = comp.get("valueCodeableConcept")
                    c_codes = {c for _, c, _ in _extract_codings(c_val_cc)}
                    c_txt = _codeable_text(c_val_cc) or str(comp.get("valueString") or "")
                    tier = _parse_acmg_tier_text_or_code(c_txt, c_codes, acmg_codes)
                    if tier:
                        acmg_alleles.append(tier)
                    if "in_cis" in c_txt.lower() or "in cis" in c_txt.lower():
                        legacy_dict["atp7b_phase_status"] = "in_cis"
                    elif "in_trans" in c_txt.lower() or "in trans" in c_txt.lower():
                        legacy_dict["atp7b_phase_status"] = "in_trans"
                    elif "homozygous" in c_txt.lower():
                        legacy_dict["atp7b_phase_status"] = "homozygous"

                top_cc = res.get("valueCodeableConcept")
                top_codes = {c for _, c, _ in _extract_codings(top_cc)}
                top_txt = (_codeable_text(top_cc) + " " + str(res.get("valueString") or "")).strip()
                if not components and top_txt or top_codes:
                    tier = _parse_acmg_tier_text_or_code(top_txt, top_codes, acmg_codes)
                    if tier:
                        if "homozygous" in top_txt.lower():
                            acmg_alleles.extend([tier, tier])
                            legacy_dict["atp7b_phase_status"] = "homozygous"
                        elif "compound" in top_txt.lower() and "heterozygous" in top_txt.lower():
                            acmg_alleles.extend([tier, tier])
                            legacy_dict["atp7b_phase_status"] = "in_trans"
                        else:
                            acmg_alleles.append(tier)

        # --------------------------------------------------------------
        # 3. Condition
        # --------------------------------------------------------------
        elif rtype == "Condition":
            ver_codes = {c for _, c, _ in _extract_codings(res.get("verificationStatus"))}
            if "entered-in-error" in ver_codes or "refuted" in ver_codes:
                continue
            clin_codes = {c for _, c, _ in _extract_codings(res.get("clinicalStatus"))}
            status_val = "ABSENT" if clin_codes & {"resolved", "inactive", "remission"} else "PRESENT"

            cond_codings = {c for _, c, _ in _extract_codings(res.get("code"))}
            cond_text = _codeable_text(res.get("code"))
            sev_codings = {c for _, c, _ in _extract_codings(res.get("severity"))}
            sev_text = _codeable_text(res.get("severity"))
            sev_val = None
            for sc, sv in snomed_cfg["severity_codes"].items():
                if sc in sev_codings or sv.lower() in sev_text:
                    sev_val = sv
                    break

            def _cond_matches(snomed_key: str, keywords: Tuple[str, ...]) -> bool:
                return bool(cond_codings & set(snomed_cfg.get(snomed_key, []))) or any(kw in cond_text for kw in keywords)

            if _cond_matches("hepatic_encephalopathy", ("hepatic encephalopathy",)):
                legacy_dict["hepatic_encephalopathy"] = status_val
            elif _cond_matches("acute_liver_injury", ("acute liver failure", "acute liver injury", "fulminant hepatitis")):
                legacy_dict["acute_liver_injury"] = status_val
            elif _cond_matches("coombs_negative_hemolytic_anemia", ("hemolytic anemia", "haemolytic anaemia")):
                legacy_dict["hemolytic_anemia"] = status_val
                if "coombs-negative" in cond_text or "coombs negative" in cond_text or "non-immune" in cond_text or "418427004" in cond_codings:
                    legacy_dict["coombs_dat_negative"] = "PRESENT"
                    legacy_dict["coombs_negative_hemolytic_anemia"] = status_val
            elif _cond_matches("family_history_wilson", ("family history of wilson",)):
                legacy_dict["Family History"] = 1 if status_val == "PRESENT" else 0
            elif _cond_matches("alcohol_use", ("alcohol",)):
                legacy_dict["Alcohol Use"] = "True" if status_val == "PRESENT" else "False"
            elif _cond_matches("kayser_fleischer_rings", ("kayser-fleischer", "kayser fleischer")):
                legacy_dict["Kayser-Fleischer Rings"] = status_val
            elif _cond_matches("dystonia", ("dystonia",)):
                legacy_dict["dystonia"] = status_val
                if sev_val:
                    legacy_dict["dystonia_severity"] = sev_val
                if status_val == "PRESENT":
                    legacy_dict["specialist_neuro_exam"] = "PRESENT"
            elif _cond_matches("dysarthria_dysphagia", ("dysarthria", "dysphagia")):
                legacy_dict["dysarthria_dysphagia"] = status_val
                if sev_val:
                    legacy_dict["dysarthria_dysphagia_severity"] = sev_val
                if status_val == "PRESENT":
                    legacy_dict["specialist_neuro_exam"] = "PRESENT"
            elif _cond_matches("tremor", ("tremor",)):
                legacy_dict["tremor"] = status_val
                if sev_val:
                    legacy_dict["tremor_severity"] = sev_val
                if status_val == "PRESENT":
                    legacy_dict["specialist_neuro_exam"] = "PRESENT"
            elif _cond_matches("parkinsonism", ("parkinson",)):
                legacy_dict["parkinsonism"] = status_val
                if sev_val:
                    legacy_dict["parkinsonism_severity"] = sev_val
                if status_val == "PRESENT":
                    legacy_dict["specialist_neuro_exam"] = "PRESENT"
            elif _cond_matches("ataxia", ("ataxia",)):
                legacy_dict["ataxia"] = status_val
                if sev_val:
                    legacy_dict["ataxia_severity"] = sev_val
                if status_val == "PRESENT":
                    legacy_dict["specialist_neuro_exam"] = "PRESENT"
            elif _cond_matches("chorea", ("chorea",)):
                legacy_dict["chorea"] = status_val
                if sev_val:
                    legacy_dict["chorea_severity"] = sev_val
                if status_val == "PRESENT":
                    legacy_dict["specialist_neuro_exam"] = "PRESENT"
            elif _cond_matches("mood_disorder", ("depress", "mood disorder", "bipolar")):
                legacy_dict["mood_disorder"] = status_val
                legacy_dict["Psychiatric Symptoms"] = 1 if status_val == "PRESENT" else 0
            elif _cond_matches("psychosis", ("psychos", "schizo")):
                legacy_dict["psychosis"] = status_val
                legacy_dict["Psychiatric Symptoms"] = 1 if status_val == "PRESENT" else 0
            elif _cond_matches("brain_mri_basal_ganglia", ("basal ganglia", "giant panda")):
                legacy_dict["basal_ganglia_t2_hyperintensity"] = status_val
                legacy_dict["brain_mri_typical"] = status_val

            metadata["mapped_resources"].append("Condition")

        # --------------------------------------------------------------
        # 4. MedicationStatement / Active MedicationRequest
        # --------------------------------------------------------------
        elif rtype in ("MedicationStatement", "MedicationRequest"):
            med_status = str(res.get("status", "")).lower()
            if med_status in ("entered-in-error", "stopped", "cancelled", "draft", "not-taken"):
                continue
            matched_reg = _match_rxnorm_or_term(res, rxnorm_cfg)
            if matched_reg:
                active_regimens.add(matched_reg)
                metadata["active_medications"].append(matched_reg)
                note_txt = " ".join(str(n.get("text", "")) for n in (res.get("note") or []) if isinstance(n, dict)).lower()
                if any(k in note_txt for k in ("initiat", "starting", "escalat", "titrat")):
                    legacy_dict["initiation_or_escalation_phase"] = "PRESENT"
                metadata["mapped_resources"].append(f"{rtype}:{matched_reg}")

        # --------------------------------------------------------------
        # 5. DiagnosticReport
        # --------------------------------------------------------------
        elif rtype == "DiagnosticReport":
            if str(res.get("status", "")).lower() in ("entered-in-error", "cancelled"):
                continue
            conc_txt = str(res.get("conclusion") or "").lower()
            for cc in res.get("conclusionCode", []) or []:
                conc_txt += " " + _codeable_text(cc)
            if any(k in conc_txt for k in ("giant panda", "basal ganglia hyperintens", "wilson brain mri")):
                legacy_dict["brain_mri_typical"] = "PRESENT"
                legacy_dict["basal_ganglia_t2_hyperintensity"] = "PRESENT"
                if "giant panda" in conc_txt:
                    legacy_dict["midbrain_giant_panda_sign"] = "PRESENT"
            if "slit-lamp" in conc_txt or "slit lamp" in conc_txt:
                if "no kayser-fleischer" in conc_txt or "absent" in conc_txt or "negative" in conc_txt:
                    legacy_dict["Kayser-Fleischer Rings"] = "ABSENT"
                    legacy_dict["kf_exam_method"] = "SLIT_LAMP"
                elif "kayser-fleischer" in conc_txt and ("present" in conc_txt or "positive" in conc_txt):
                    legacy_dict["Kayser-Fleischer Rings"] = "PRESENT"
                    legacy_dict["kf_exam_method"] = "SLIT_LAMP"
            if "rhodanine" in conc_txt:
                if "positive" in conc_txt or "present" in conc_txt:
                    legacy_dict["rhodanine_stain"] = "PRESENT"
                elif "negative" in conc_txt or "absent" in conc_txt:
                    legacy_dict["rhodanine_stain"] = "ABSENT"
            metadata["mapped_resources"].append("DiagnosticReport")

    # Resolve combined active treatment regimen
    if active_regimens:
        if ("D_PENICILLAMINE" in active_regimens or "TRIENTINE" in active_regimens) and "ZINC" in active_regimens:
            legacy_dict["treatment_regimen"] = "DUAL_CHELATOR_ZINC"
        elif "D_PENICILLAMINE" in active_regimens:
            legacy_dict["treatment_regimen"] = "D_PENICILLAMINE"
        elif "TRIENTINE" in active_regimens:
            legacy_dict["treatment_regimen"] = "TRIENTINE"
        elif "ZINC" in active_regimens:
            legacy_dict["treatment_regimen"] = "ZINC"

    # Resolve ATP7B alleles collected from Observations
    if acmg_alleles:
        legacy_dict["atp7b_allele_1_tier"] = acmg_alleles[0]
        legacy_dict["atp7b_allele_2_tier"] = acmg_alleles[1] if len(acmg_alleles) > 1 else "NONE"
        if "atp7b_phase_status" not in legacy_dict:
            if len(acmg_alleles) >= 2 and acmg_alleles[0] in ("P", "LP") and acmg_alleles[1] in ("P", "LP"):
                legacy_dict["atp7b_phase_status"] = "unknown"
            elif acmg_alleles[0] in ("P", "LP"):
                legacy_dict["atp7b_phase_status"] = "single_allele"

    patient_schema = PatientClinicalSchema.from_legacy_dict(legacy_dict, thresholds=cfg)
    return patient_schema, metadata


def build_fhir_risk_assessment(
    patient_id: str,
    patient_schema: PatientClinicalSchema,
    leipzig_result: LeipzigEvaluationResult,
    safety_result: ClinicalSafetyResult,
    ml_probability: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Serializes Phase 1 Leipzig + Phase 2 Clinical Safety + optional ML risk
    into a valid HL7 FHIR R4 Bundle containing `RiskAssessment` and `DetectedIssue` resources.
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    env = safety_result.safe_response_envelope
    ra_id = f"neuromed-ra-{uuid.uuid4().hex[:12]}"

    prediction_entry: Dict[str, Any] = {
        "outcome": {
            "coding": [
                {
                    "system": "http://snomed.info/sct",
                    "code": "88518009",
                    "display": "Wilson disease",
                }
            ],
            "text": leipzig_result.diagnostic_label,
        },
        "qualitativeRisk": {
            "coding": [
                {
                    "system": "http://neuromed.ai/fhir/CodeSystem/risk-tier",
                    "code": env.effective_risk_tier,
                    "display": env.effective_risk_tier.replace("_", " ").title(),
                }
            ]
        },
        "rationale": (
            f"Confirmed Leipzig Score: {leipzig_result.confirmed_leipzig_score} "
            f"(category={leipzig_result.diagnostic_category}); "
            f"Unassessed domains: {leipzig_result.unassessed_domains}; "
            f"NWI={safety_result.alf_assessment.new_wilson_index_score}/20; "
            f"Safety Override Applied={env.override_applied}."
        ),
    }
    if ml_probability is not None:
        prediction_entry["probabilityDecimal"] = round(float(ml_probability), 4)

    mitigation_parts = list(env.required_clinical_actions) + [f"PROHIBITED: {p}" for p in env.prohibited_actions]
    risk_assessment: Dict[str, Any] = {
        "resourceType": "RiskAssessment",
        "id": ra_id,
        "status": "final",
        "subject": {"reference": f"Patient/{patient_id}"},
        "occurrenceDateTime": now_iso,
        "method": {
            "text": "NeuroMed AI Composite (EASL/AASLD 7-Domain Leipzig + Phase 2 Clinical Safety + Calibrated ML Ensemble)"
        },
        "prediction": [prediction_entry],
        "mitigation": " | ".join(mitigation_parts) if mitigation_parts else "Follow specialist hepatology/neurology guidance.",
        "extension": [
            {
                "url": "http://neuromed.ai/fhir/StructureDefinition/confirmed-leipzig-score",
                "valueInteger": leipzig_result.confirmed_leipzig_score,
            },
            {
                "url": "http://neuromed.ai/fhir/StructureDefinition/unassessed-domains",
                "valueString": ",".join(leipzig_result.unassessed_domains),
            },
            {
                "url": "http://neuromed.ai/fhir/StructureDefinition/safety-override-applied",
                "valueBoolean": env.override_applied,
            },
        ],
        "note": [
            {"text": w} for w in (leipzig_result.warnings + safety_result.specimen_quality_warnings)
        ],
    }

    detected_issues: List[Dict[str, Any]] = []
    for alert in safety_result.alerts:
        if alert.severity not in (AlertSeverity.CRITICAL, AlertSeverity.WARNING):
            continue
        di_id = f"neuromed-di-{uuid.uuid4().hex[:10]}"
        detected_issues.append(
            {
                "resourceType": "DetectedIssue",
                "id": di_id,
                "status": "final",
                "severity": "high" if alert.severity == AlertSeverity.CRITICAL else "moderate",
                "patient": {"reference": f"Patient/{patient_id}"},
                "identifiedDateTime": now_iso,
                "code": {
                    "coding": [
                        {
                            "system": "http://neuromed.ai/fhir/CodeSystem/safety-alerts",
                            "code": alert.alert_id,
                            "display": alert.title,
                        }
                    ],
                    "text": alert.title,
                },
                "detail": f"{alert.message} [Ref: {alert.guideline_reference}]",
                "mitigation": [
                    {
                        "action": {
                            "text": alert.recommended_action,
                        }
                    }
                ],
            }
        )

    entries = [{"resource": risk_assessment}] + [{"resource": di} for di in detected_issues]
    return {
        "resourceType": "Bundle",
        "type": "collection",
        "timestamp": now_iso,
        "risk_assessment": risk_assessment,
        "detected_issues": detected_issues,
        "entry": entries,
    }
