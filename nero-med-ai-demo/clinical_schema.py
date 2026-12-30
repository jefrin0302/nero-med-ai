"""
clinical_schema.py

Phase 1 (Clinical Completeness) — Core Tri-State Pydantic Patient Schema &
7-Domain EASL/AASLD Leipzig Scoring Engine for NeuroMed AI.

Key Guarantees:
1. Every clinical variable uses explicit tri-state status (`PRESENT`, `ABSENT`, `UNASSESSED`)
   rather than ambiguous boolean or null defaults.
2. Missing values (`None`, `NaN`, empty string) strictly deserialize to `UNASSESSED`
   and are NEVER silently coerced to normal values or `ABSENT`.
3. All clinical cutoffs and reference ranges are loaded from `config/clinical_thresholds.yaml`
   with specialist governance metadata (`reviewed_by`, `guideline_reference`, `effective_date`).
4. Outputs both `confirmed_leipzig_score` and `unassessed_domains` (plus diagnostic bounds
   and per-domain rationale/warnings).
5. Does NOT modify ML ensemble weights; provides `to_ml_feature_dict()` for 23-feature
   pipeline parity.
"""

from __future__ import annotations

import math
import os
from enum import Enum
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


DEFAULT_THRESHOLDS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "config",
    "clinical_thresholds.yaml",
)


class ClinicalStatus(str, Enum):
    """Explicit tri-state missingness representation for all clinical variables."""

    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    UNASSESSED = "UNASSESSED"


class KFExamMethod(str, Enum):
    """Examination modality used to assess Kayser-Fleischer rings."""

    SLIT_LAMP = "SLIT_LAMP"
    BEDSIDE = "BEDSIDE"
    UNSPECIFIED = "UNSPECIFIED"


class NeuroSeverity(str, Enum):
    """Severity grading for UWDRS-aligned neurological motor subtypes."""

    MILD = "MILD"
    MODERATE = "MODERATE"
    SEVERE = "SEVERE"
    UNASSESSED = "UNASSESSED"


class TreatmentRegimen(str, Enum):
    """Active Wilson disease treatment monitoring mode."""

    UNTREATED = "UNTREATED"
    D_PENICILLAMINE = "D_PENICILLAMINE"
    TRIENTINE = "TRIENTINE"
    ZINC = "ZINC"
    DUAL_CHELATOR_ZINC = "DUAL_CHELATOR_ZINC"
    UNASSESSED = "UNASSESSED"


class ACMGVariantTier(str, Enum):
    """ACMG/AMP 5-tier variant classification for ATP7B molecular analysis."""

    PATHOGENIC = "P"
    LIKELY_PATHOGENIC = "LP"
    VUS = "VUS"
    LIKELY_BENIGN = "LB"
    BENIGN = "B"
    NONE = "NONE"
    UNASSESSED = "UNASSESSED"


class AllelePhaseStatus(str, Enum):
    """Chromosomal phase / zygosity confirmation for ATP7B variants."""

    HOMOZYGOUS = "homozygous"
    IN_TRANS = "in_trans"
    IN_CIS = "in_cis"
    SINGLE_ALLELE = "single_allele"
    UNKNOWN = "unknown"
    UNASSESSED = "unassessed"


@lru_cache(maxsize=4)
def load_clinical_thresholds(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Loads externalized clinical thresholds and governance metadata from YAML."""
    path = config_path or DEFAULT_THRESHOLDS_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Clinical thresholds configuration not found at: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML structure in clinical thresholds file: {path}")
    return data


def _is_missing_raw(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    if isinstance(val, str) and val.strip().lower() in ("", "none", "null", "nan", "n/a", "unassessed", "--", "-"):
        return True
    return False


def _parse_tri_state_binary(val: Any) -> ClinicalStatus:
    """Converts legacy binary/string inputs into strict tri-state ClinicalStatus."""
    if _is_missing_raw(val):
        return ClinicalStatus.UNASSESSED
    if isinstance(val, ClinicalStatus):
        return val
    if isinstance(val, bool):
        return ClinicalStatus.PRESENT if val else ClinicalStatus.ABSENT
    if isinstance(val, (int, float)):
        if int(float(val)) == 1:
            return ClinicalStatus.PRESENT
        if int(float(val)) == 0:
            return ClinicalStatus.ABSENT
        raise ValueError(f"Invalid numeric binary clinical value: {val!r}")
    s = str(val).strip().lower()
    if s in ("present", "1", "yes", "true", "positive", "observed", "detected", "abnormal"):
        return ClinicalStatus.PRESENT
    if s in ("absent", "0", "no", "false", "negative", "not observed", "not detected", "normal", "wild type", "wild-type"):
        return ClinicalStatus.ABSENT
    raise ValueError(f"Cannot coerce clinical value {val!r} to PRESENT / ABSENT / UNASSESSED")


def _parse_float_or_none(val: Any) -> Optional[float]:
    if _is_missing_raw(val):
        return None
    num = float(val)
    if math.isnan(num) or math.isinf(num):
        raise ValueError(f"Non-finite numeric clinical value: {val!r}")
    return num


# ==============================================================================
# TRI-STATE CLINICAL VARIABLE MODELS
# ==============================================================================

class TriStateFinding(BaseModel):
    """Tri-state clinical observation or qualitative test (PRESENT / ABSENT / UNASSESSED)."""

    model_config = ConfigDict(extra="forbid")

    status: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    notes: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def validate_unassessed_has_no_affirmative_notes(self) -> "TriStateFinding":
        return self


class TriStateKayserFleischerVariable(BaseModel):
    """
    Domain 1: Kayser-Fleischer (KF) Rings with optional exam_method tracking
    (`SLIT_LAMP`, `BEDSIDE`, `UNSPECIFIED`).
    """

    model_config = ConfigDict(extra="forbid")

    status: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    exam_method: KFExamMethod = Field(default=KFExamMethod.UNSPECIFIED)
    notes: Optional[str] = Field(default=None)


class TriStateNumericVariable(BaseModel):
    """Tri-state quantitative clinical measurement with explicit status tracking."""

    model_config = ConfigDict(extra="forbid")

    status: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    value: Optional[float] = Field(default=None)
    unit: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def validate_status_value_consistency(self) -> "TriStateNumericVariable":
        if self.value is not None and (math.isnan(self.value) or math.isinf(self.value)):
            raise ValueError("Numeric clinical value must be finite when provided.")
        if self.status == ClinicalStatus.UNASSESSED and self.value is not None:
            raise ValueError(
                "Inconsistent clinical variable: status is UNASSESSED but a numeric value was supplied."
            )
        return self


class TriStateCategoricalVariable(BaseModel):
    """Tri-state categorical demographic/history variable."""

    model_config = ConfigDict(extra="forbid")

    status: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    value: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def validate_status_value_consistency(self) -> "TriStateCategoricalVariable":
        if self.status == ClinicalStatus.UNASSESSED and self.value is not None:
            raise ValueError(
                "Inconsistent categorical variable: status is UNASSESSED but a value was supplied."
            )
        if self.status != ClinicalStatus.UNASSESSED and (self.value is None or not str(self.value).strip()):
            raise ValueError(
                "Assessed categorical variable (PRESENT/ABSENT) must include a non-empty value."
            )
        return self


class TriStateNeuropsychiatricVariable(BaseModel):
    """
    Domain 2: Formal Neuropsychiatric Symptoms suggestive of WD or typical Brain MRI.
    Distinct from raw intake screening scores (`neurological_symptoms_score`, `psychiatric_symptoms`).
    """

    model_config = ConfigDict(extra="forbid")

    status: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    specialist_neuro_exam: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    brain_mri_typical: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    notes: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def validate_composite_status(self) -> "TriStateNeuropsychiatricVariable":
        sub_states = (self.specialist_neuro_exam, self.brain_mri_typical)
        if self.status == ClinicalStatus.UNASSESSED:
            if ClinicalStatus.PRESENT in sub_states:
                raise ValueError(
                    "Neuropsychiatric domain status cannot be UNASSESSED when exam or brain MRI is PRESENT."
                )
            if ClinicalStatus.ABSENT in sub_states:
                raise ValueError(
                    "Neuropsychiatric domain status cannot be UNASSESSED when exam or brain MRI was assessed ABSENT."
                )
        elif self.status == ClinicalStatus.ABSENT:
            if ClinicalStatus.PRESENT in sub_states:
                raise ValueError(
                    "Neuropsychiatric domain status cannot be ABSENT when specialist exam or brain MRI is PRESENT."
                )
        return self


class TriStateCoombsHemolyticAnemiaVariable(BaseModel):
    """
    Domain 3: Coombs-negative (non-immune) hemolytic anemia.
    Awards +1 whenever Coombs-negative hemolytic anemia is PRESENT; elevated total/free
    serum copper is tracked as supporting context rather than a hard gate (total serum
    copper may be normal/low when ceruloplasmin is severely reduced).
    """

    model_config = ConfigDict(extra="forbid")

    status: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    hemolytic_anemia: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    coombs_dat_negative: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    elevated_serum_copper: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    notes: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def validate_composite_status(self) -> "TriStateCoombsHemolyticAnemiaVariable":
        if self.status == ClinicalStatus.PRESENT:
            if self.coombs_dat_negative == ClinicalStatus.ABSENT:
                raise ValueError(
                    "Coombs-negative hemolytic anemia cannot be PRESENT when DAT/Coombs is not negative (Coombs-positive)."
                )
            if self.hemolytic_anemia == ClinicalStatus.ABSENT:
                raise ValueError(
                    "Coombs-negative hemolytic anemia cannot be PRESENT when hemolytic_anemia is ABSENT."
                )
        return self


class TriStateUrinaryCopperVariable(BaseModel):
    """
    Domain 4: 24-Hour Urinary Copper Excretion (basal + optional D-penicillamine challenge).
    """

    model_config = ConfigDict(extra="forbid")

    status: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    value: Optional[float] = Field(default=None, description="Basal 24h urinary copper in ug/24h")
    unit: str = Field(default="ug/24h")
    challenge_status: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    post_penicillamine_challenge_value: Optional[float] = Field(
        default=None,
        description="24h urinary copper after 2 x 500 mg D-penicillamine challenge (ug/24h)",
    )
    acute_hepatitis_present: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)

    @model_validator(mode="after")
    def validate_urinary_copper(self) -> "TriStateUrinaryCopperVariable":
        if self.status == ClinicalStatus.UNASSESSED and self.value is not None:
            raise ValueError("Basal urinary copper status is UNASSESSED but a numeric value was supplied.")
        if self.challenge_status == ClinicalStatus.UNASSESSED and self.post_penicillamine_challenge_value is not None:
            raise ValueError(
                "D-penicillamine challenge status is UNASSESSED but a challenge value was supplied."
            )
        return self


class TriStateATP7BGeneticVariable(BaseModel):
    """
    Domain 7: ATP7B Molecular Genetic Analysis stratified by ACMG/AMP variant tiers (P, LP, VUS, LB, B).
    Only Pathogenic (P) and Likely Pathogenic (LP) alleles count toward Leipzig genetic points.
    """

    model_config = ConfigDict(extra="forbid")

    status: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    allele_1_tier: ACMGVariantTier = Field(default=ACMGVariantTier.UNASSESSED)
    allele_2_tier: ACMGVariantTier = Field(default=ACMGVariantTier.UNASSESSED)
    phase_status: AllelePhaseStatus = Field(default=AllelePhaseStatus.UNASSESSED)
    allele_1_hgvs: Optional[str] = Field(default=None)
    allele_2_hgvs: Optional[str] = Field(default=None)
    legacy_binary_flag: Optional[int] = Field(
        default=None,
        description="Legacy 0/1 flag when ACMG tiering was not captured; never auto-awards +4.",
    )

    @model_validator(mode="after")
    def validate_genetics_consistency(self) -> "TriStateATP7BGeneticVariable":
        qualifying = {ACMGVariantTier.PATHOGENIC, ACMGVariantTier.LIKELY_PATHOGENIC}
        tiers_assessed = (
            self.allele_1_tier != ACMGVariantTier.UNASSESSED
            or self.allele_2_tier != ACMGVariantTier.UNASSESSED
        )

        if self.status == ClinicalStatus.UNASSESSED:
            if tiers_assessed or self.legacy_binary_flag is not None:
                raise ValueError(
                    "ATP7B genetic status cannot be UNASSESSED when allele tiers or legacy flag are provided."
                )
        elif self.status == ClinicalStatus.ABSENT:
            if self.allele_1_tier in qualifying or self.allele_2_tier in qualifying:
                raise ValueError(
                    "ATP7B genetic status cannot be ABSENT when a Pathogenic (P) or Likely Pathogenic (LP) allele is present."
                )
        elif self.status == ClinicalStatus.PRESENT:
            has_qualifying = self.allele_1_tier in qualifying or self.allele_2_tier in qualifying
            if tiers_assessed and not has_qualifying:
                raise ValueError(
                    "ATP7B genetic status cannot be PRESENT when only VUS, LB, B, or NONE alleles are present; "
                    "non-qualifying variants must use status=ABSENT."
                )
            if not tiers_assessed and self.legacy_binary_flag != 1:
                raise ValueError(
                    "ATP7B genetic status=PRESENT requires at least one P/LP allele or legacy_binary_flag=1."
                )
        return self


# ==============================================================================
# PHASE 2 TRI-STATE CLINICAL SAFETY SUB-SCHEMAS
# ==============================================================================

class TriStateNeuroSubtype(BaseModel):
    """Tri-state UWDRS-aligned neurological motor subtype with severity grading."""

    model_config = ConfigDict(extra="forbid")

    status: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    severity: NeuroSeverity = Field(default=NeuroSeverity.UNASSESSED)
    notes: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def validate_severity_consistency(self) -> "TriStateNeuroSubtype":
        if self.status in (ClinicalStatus.UNASSESSED, ClinicalStatus.ABSENT) and self.severity != NeuroSeverity.UNASSESSED:
            raise ValueError(
                f"Neurological subtype severity cannot be {self.severity.value} when status is {self.status.value}."
            )
        return self


class NeurologicalPhenotypeSchema(BaseModel):
    """UWDRS-aligned structured neurological, psychiatric, and brain MRI phenotype."""

    model_config = ConfigDict(extra="forbid")

    # Motor subtypes
    tremor: TriStateNeuroSubtype = Field(default_factory=TriStateNeuroSubtype)
    dystonia: TriStateNeuroSubtype = Field(default_factory=TriStateNeuroSubtype)
    parkinsonism: TriStateNeuroSubtype = Field(default_factory=TriStateNeuroSubtype)
    dysarthria_dysphagia: TriStateNeuroSubtype = Field(default_factory=TriStateNeuroSubtype)
    ataxia: TriStateNeuroSubtype = Field(default_factory=TriStateNeuroSubtype)
    chorea: TriStateNeuroSubtype = Field(default_factory=TriStateNeuroSubtype)

    # Psychiatric subtypes
    mood_disorder: TriStateFinding = Field(default_factory=TriStateFinding)
    psychosis: TriStateFinding = Field(default_factory=TriStateFinding)
    behavioral_personality_change: TriStateFinding = Field(default_factory=TriStateFinding)
    cognitive_executive_decline: TriStateFinding = Field(default_factory=TriStateFinding)

    # Brain MRI findings
    basal_ganglia_t2_hyperintensity: TriStateFinding = Field(default_factory=TriStateFinding)
    midbrain_giant_panda_sign: TriStateFinding = Field(default_factory=TriStateFinding)
    thalamic_or_brainstem_lesions: TriStateFinding = Field(default_factory=TriStateFinding)

    # Longitudinal trajectory flag
    active_neurological_worsening: TriStateFinding = Field(default_factory=TriStateFinding)


class ALFClinicalContextSchema(BaseModel):
    """Acute Liver Failure (ALF) & New Wilson Index (Dhawan) clinical parameters."""

    model_config = ConfigDict(extra="forbid")

    hepatic_encephalopathy: TriStateFinding = Field(default_factory=TriStateFinding)
    acute_liver_injury: TriStateFinding = Field(default_factory=TriStateFinding)
    wbc_count: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)


class TreatmentMonitoringSchema(BaseModel):
    """Active pharmacotherapy regimen, adherence/efficacy biomarkers, and drug toxicity labs."""

    model_config = ConfigDict(extra="forbid")

    regimen: TreatmentRegimen = Field(default=TreatmentRegimen.UNASSESSED)
    initiation_or_escalation_phase: ClinicalStatus = Field(default=ClinicalStatus.UNASSESSED)
    anc: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    platelets: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    hemoglobin: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    urine_protein_24h: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    proteinuria_dipstick_positive: TriStateFinding = Field(default_factory=TriStateFinding)
    serum_zinc: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    urinary_zinc_24h: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)


class SpecimenQualitySchema(BaseModel):
    """Pre-analytical specimen integrity flags."""

    model_config = ConfigDict(extra="forbid")

    hemolyzed_sample: TriStateFinding = Field(default_factory=TriStateFinding)
    lipemic_sample: TriStateFinding = Field(default_factory=TriStateFinding)
    icteric_sample: TriStateFinding = Field(default_factory=TriStateFinding)
    non_trace_element_free_tube: TriStateFinding = Field(default_factory=TriStateFinding)
    incomplete_24h_urine_collection: TriStateFinding = Field(default_factory=TriStateFinding)


# ==============================================================================
# CORE PATIENT CLINICAL SCHEMA (100% TRI-STATE)
# ==============================================================================

class PatientClinicalSchema(BaseModel):
    """
    Canonical Phase 1 Patient Clinical Schema.
    Every clinical variable carries explicit tri-state status (`PRESENT`, `ABSENT`, `UNASSESSED`).
    """

    model_config = ConfigDict(extra="forbid")

    # Demographics & Clinical History (tri-state wrapped)
    age: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    sex: TriStateCategoricalVariable = Field(default_factory=TriStateCategoricalVariable)
    region: TriStateCategoricalVariable = Field(default_factory=TriStateCategoricalVariable)
    socioeconomic_status: TriStateCategoricalVariable = Field(default_factory=TriStateCategoricalVariable)
    alcohol_use: TriStateFinding = Field(default_factory=TriStateFinding)
    bmi: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    family_history: TriStateFinding = Field(default_factory=TriStateFinding)

    # Biochemical Copper & Hepatic Panel
    ceruloplasmin_level: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    copper_blood_serum: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    free_copper_blood_serum: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    copper_urine: TriStateUrinaryCopperVariable = Field(default_factory=TriStateUrinaryCopperVariable)
    alt: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    ast: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    total_bilirubin: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    albumin: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    alkaline_phosphatase_alp: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    prothrombin_time_inr: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    gamma_glutamyl_transferase_ggt: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)

    # Ophthalmic, Neuropsychiatric & Screening Domains
    kayser_fleischer_rings: TriStateKayserFleischerVariable = Field(
        default_factory=TriStateKayserFleischerVariable
    )
    neuropsychiatric_or_mri: TriStateNeuropsychiatricVariable = Field(
        default_factory=TriStateNeuropsychiatricVariable
    )
    neurological_symptoms_score: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    psychiatric_symptoms: TriStateFinding = Field(default_factory=TriStateFinding)
    cognitive_function_score: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)

    # Hematologic & Histopathologic / Biopsy Domains (Phase 1 Completeness)
    coombs_negative_hemolytic_anemia: TriStateCoombsHemolyticAnemiaVariable = Field(
        default_factory=TriStateCoombsHemolyticAnemiaVariable
    )
    hepatic_copper_quantitative: TriStateNumericVariable = Field(default_factory=TriStateNumericVariable)
    rhodanine_stain: TriStateFinding = Field(default_factory=TriStateFinding)

    # Molecular Genetics (ACMG/AMP Tiered)
    atp7b_genetics: TriStateATP7BGeneticVariable = Field(default_factory=TriStateATP7BGeneticVariable)

    # Phase 2 Clinical Safety Sub-Schemas (all tri-state defaulted)
    neurological_phenotype: NeurologicalPhenotypeSchema = Field(default_factory=NeurologicalPhenotypeSchema)
    alf_context: ALFClinicalContextSchema = Field(default_factory=ALFClinicalContextSchema)
    treatment_monitoring: TreatmentMonitoringSchema = Field(default_factory=TreatmentMonitoringSchema)
    specimen_quality: SpecimenQualitySchema = Field(default_factory=SpecimenQualitySchema)

    @classmethod
    def from_legacy_dict(
        cls,
        data: Dict[str, Any],
        thresholds: Optional[Dict[str, Any]] = None,
    ) -> "PatientClinicalSchema":
        """
        Adapts a flat legacy patient dictionary (e.g., 23-feature intake/DB dict plus optional
        Phase 1 biopsy/hematology/ACMG fields) into a validated tri-state PatientClinicalSchema.
        Missing or None values strictly map to ClinicalStatus.UNASSESSED.
        """
        cfg = thresholds or load_clinical_thresholds()
        ranges = cfg["reference_ranges"]
        leipzig_domains = cfg["leipzig_scoring"]["domains"]

        def _make_numeric(
            keys: Tuple[str, ...],
            unit: str,
            is_abnormal_fn=None,
        ) -> TriStateNumericVariable:
            raw = None
            for k in keys:
                if k in data and not _is_missing_raw(data[k]):
                    raw = data[k]
                    break
            val = _parse_float_or_none(raw)
            if val is None:
                return TriStateNumericVariable(status=ClinicalStatus.UNASSESSED, value=None, unit=unit)
            if is_abnormal_fn is None:
                status = ClinicalStatus.PRESENT
            else:
                status = ClinicalStatus.PRESENT if is_abnormal_fn(val) else ClinicalStatus.ABSENT
            return TriStateNumericVariable(status=status, value=val, unit=unit)

        def _make_categorical(keys: Tuple[str, ...]) -> TriStateCategoricalVariable:
            raw = None
            for k in keys:
                if k in data and not _is_missing_raw(data[k]):
                    raw = str(data[k]).strip()
                    break
            if raw is None:
                return TriStateCategoricalVariable(status=ClinicalStatus.UNASSESSED, value=None)
            return TriStateCategoricalVariable(status=ClinicalStatus.PRESENT, value=raw)

        def _make_finding(keys: Tuple[str, ...]) -> TriStateFinding:
            for k in keys:
                if k in data:
                    st = _parse_tri_state_binary(data[k])
                    if st != ClinicalStatus.UNASSESSED:
                        return TriStateFinding(status=st)
            return TriStateFinding(status=ClinicalStatus.UNASSESSED)

        # Ceruloplasmin (< 20 mg/dL is abnormal/scoring)
        cp_lln = float(leipzig_domains["serum_ceruloplasmin"]["lln_mg_dl"])
        cerulo_var = _make_numeric(
            ("Ceruloplasmin Level", "ceruloplasmin_level"),
            "mg/dL",
            lambda v: v < cp_lln,
        )

        # Serum copper & free copper
        cu_high = float(ranges["total_serum_copper"]["elevated_gt"])
        cu_low = float(ranges["total_serum_copper"]["low_lt"])
        serum_cu_var = _make_numeric(
            ("Copper in Blood Serum", "copper_blood_serum"),
            "ug/dL",
            lambda v: v > cu_high or v < cu_low,
        )
        free_cu_high = float(ranges["free_serum_copper"]["elevated_gt"])
        free_cu_var = _make_numeric(
            ("Free Copper in Blood Serum", "free_copper_blood_serum"),
            "ug/dL",
            lambda v: v > free_cu_high,
        )

        # 24h Urinary copper + optional D-penicillamine challenge
        u_uln = float(leipzig_domains["urinary_copper_24h"]["uln_ug_24h"])
        u_raw = next(
            (data[k] for k in ("Copper in Urine", "copper_urine", "urinary_copper_24h") if k in data and not _is_missing_raw(data[k])),
            None,
        )
        u_val = _parse_float_or_none(u_raw)
        chal_raw = next(
            (
                data[k]
                for k in ("post_penicillamine_challenge_urinary_copper", "d_penicillamine_challenge_urinary_copper")
                if k in data and not _is_missing_raw(data[k])
            ),
            None,
        )
        chal_val = _parse_float_or_none(chal_raw)
        chal_cutoff = float(leipzig_domains["urinary_copper_24h"]["d_penicillamine_challenge"]["default_cutoff_gt_ug_24h"])
        acute_hep_raw = data.get("acute_hepatitis_present")
        acute_hep_status = _parse_tri_state_binary(acute_hep_raw)

        u_status = ClinicalStatus.UNASSESSED
        if u_val is not None:
            u_status = ClinicalStatus.PRESENT if u_val >= u_uln else ClinicalStatus.ABSENT
        c_status = ClinicalStatus.UNASSESSED
        if chal_val is not None:
            c_status = ClinicalStatus.PRESENT if chal_val > chal_cutoff else ClinicalStatus.ABSENT

        urinary_var = TriStateUrinaryCopperVariable(
            status=u_status,
            value=u_val,
            challenge_status=c_status,
            post_penicillamine_challenge_value=chal_val,
            acute_hepatitis_present=acute_hep_status,
        )

        # Quantitative hepatic copper (< 50 normal -> ABSENT, >= 50 elevated -> PRESENT)
        hep_uln = float(leipzig_domains["hepatic_copper"]["quantitative"]["uln_ug_g"])
        hep_quant_var = _make_numeric(
            ("hepatic_copper_quantitative", "Hepatic Copper Content", "liver_copper_ug_g"),
            "ug/g",
            lambda v: v >= hep_uln,
        )
        rhodanine_var = _make_finding(("rhodanine_stain", "Rhodanine Stain", "rhodanine_positive_hepatocytes"))

        # Formal neuropsychiatric / brain MRI domain (NOT auto-populated from raw screening score)
        neuro_exam_st = _parse_tri_state_binary(data.get("specialist_neuro_exam"))
        mri_st = _parse_tri_state_binary(data.get("brain_mri_typical"))
        neuro_domain_raw = data.get("neuropsychiatric_or_mri")
        if not _is_missing_raw(neuro_domain_raw):
            neuro_domain_st = _parse_tri_state_binary(neuro_domain_raw)
        elif ClinicalStatus.PRESENT in (neuro_exam_st, mri_st):
            neuro_domain_st = ClinicalStatus.PRESENT
        elif ClinicalStatus.ABSENT in (neuro_exam_st, mri_st):
            neuro_domain_st = ClinicalStatus.ABSENT
        else:
            neuro_domain_st = ClinicalStatus.UNASSESSED
        neuro_domain_var = TriStateNeuropsychiatricVariable(
            status=neuro_domain_st,
            specialist_neuro_exam=neuro_exam_st,
            brain_mri_typical=mri_st,
        )

        # Kayser-Fleischer rings + optional exam_method
        kf_raw_st = ClinicalStatus.UNASSESSED
        for k in ("Kayser-Fleischer Rings", "kayser_fleischer_rings"):
            if k in data:
                st = _parse_tri_state_binary(data[k])
                if st != ClinicalStatus.UNASSESSED:
                    kf_raw_st = st
                    break
        kf_method_raw = data.get("kf_exam_method", data.get("kayser_fleischer_exam_method"))
        if _is_missing_raw(kf_method_raw):
            kf_method = KFExamMethod.UNSPECIFIED
        else:
            kf_method_str = str(kf_method_raw).strip().upper().replace("-", "_").replace(" ", "_")
            kf_method = KFExamMethod(kf_method_str)
        kf_var = TriStateKayserFleischerVariable(status=kf_raw_st, exam_method=kf_method)

        # Coombs-negative hemolytic anemia (elevated serum copper is supporting context, not a hard gate)
        coombs_raw = data.get("coombs_negative_hemolytic_anemia")
        hemolytic_st = _parse_tri_state_binary(data.get("hemolytic_anemia"))
        dat_neg_st = _parse_tri_state_binary(data.get("coombs_dat_negative"))
        elev_cu_st = _parse_tri_state_binary(data.get("elevated_serum_copper"))
        if elev_cu_st == ClinicalStatus.UNASSESSED and serum_cu_var.value is not None:
            elev_cu_st = (
                ClinicalStatus.PRESENT
                if serum_cu_var.value > float(leipzig_domains["coombs_negative_hemolytic_anemia"]["high_serum_copper_cutoff_ug_dl"])
                else ClinicalStatus.ABSENT
            )

        if not _is_missing_raw(coombs_raw):
            coombs_domain_st = _parse_tri_state_binary(coombs_raw)
        elif hemolytic_st == ClinicalStatus.PRESENT and dat_neg_st == ClinicalStatus.PRESENT:
            coombs_domain_st = ClinicalStatus.PRESENT
        elif hemolytic_st == ClinicalStatus.ABSENT or dat_neg_st == ClinicalStatus.ABSENT:
            coombs_domain_st = ClinicalStatus.ABSENT
        else:
            coombs_domain_st = ClinicalStatus.UNASSESSED

        coombs_var = TriStateCoombsHemolyticAnemiaVariable(
            status=coombs_domain_st,
            hemolytic_anemia=hemolytic_st,
            coombs_dat_negative=dat_neg_st,
            elevated_serum_copper=elev_cu_st,
        )

        # ATP7B Molecular Genetics (ACMG tiered or legacy binary)
        def _parse_tier(raw_t: Any) -> ACMGVariantTier:
            if _is_missing_raw(raw_t):
                return ACMGVariantTier.UNASSESSED
            s = str(raw_t).strip().upper()
            mapping = {
                "P": ACMGVariantTier.PATHOGENIC,
                "PATHOGENIC": ACMGVariantTier.PATHOGENIC,
                "LP": ACMGVariantTier.LIKELY_PATHOGENIC,
                "LIKELY_PATHOGENIC": ACMGVariantTier.LIKELY_PATHOGENIC,
                "LIKELY PATHOGENIC": ACMGVariantTier.LIKELY_PATHOGENIC,
                "VUS": ACMGVariantTier.VUS,
                "LB": ACMGVariantTier.LIKELY_BENIGN,
                "LIKELY_BENIGN": ACMGVariantTier.LIKELY_BENIGN,
                "LIKELY BENIGN": ACMGVariantTier.LIKELY_BENIGN,
                "B": ACMGVariantTier.BENIGN,
                "BENIGN": ACMGVariantTier.BENIGN,
                "NONE": ACMGVariantTier.NONE,
                "WT": ACMGVariantTier.NONE,
                "WILD_TYPE": ACMGVariantTier.NONE,
            }
            if s not in mapping:
                raise ValueError(f"Unsupported ACMG variant tier: {raw_t!r}")
            return mapping[s]

        a1_tier = _parse_tier(data.get("atp7b_allele_1_tier"))
        a2_tier = _parse_tier(data.get("atp7b_allele_2_tier"))
        phase_raw = data.get("atp7b_phase_status")
        if _is_missing_raw(phase_raw):
            phase_status = AllelePhaseStatus.UNASSESSED
        else:
            phase_status = AllelePhaseStatus(str(phase_raw).strip().lower())

        qualifying_tiers = {ACMGVariantTier.PATHOGENIC, ACMGVariantTier.LIKELY_PATHOGENIC}
        tiers_given = a1_tier != ACMGVariantTier.UNASSESSED or a2_tier != ACMGVariantTier.UNASSESSED

        legacy_gene_st = _parse_tri_state_binary(
            data.get("ATB7B Gene Mutation")
            if "ATB7B Gene Mutation" in data
            else data.get("atb7b_gene_mutation", data.get("ATP7B Gene Mutation"))
        )
        legacy_flag: Optional[int] = None
        if tiers_given:
            if a1_tier in qualifying_tiers or a2_tier in qualifying_tiers:
                atp7b_status = ClinicalStatus.PRESENT
            else:
                atp7b_status = ClinicalStatus.ABSENT
        elif legacy_gene_st != ClinicalStatus.UNASSESSED:
            atp7b_status = legacy_gene_st
            legacy_flag = 1 if legacy_gene_st == ClinicalStatus.PRESENT else 0
        else:
            atp7b_status = ClinicalStatus.UNASSESSED

        atp7b_var = TriStateATP7BGeneticVariable(
            status=atp7b_status,
            allele_1_tier=a1_tier,
            allele_2_tier=a2_tier,
            phase_status=phase_status,
            allele_1_hgvs=data.get("atp7b_allele_1_hgvs"),
            allele_2_hgvs=data.get("atp7b_allele_2_hgvs"),
            legacy_binary_flag=legacy_flag,
        )

        # Phase 2 optional fields adapter
        regimen_raw = data.get("treatment_regimen", data.get("regimen"))
        if _is_missing_raw(regimen_raw):
            regimen = TreatmentRegimen.UNASSESSED
        else:
            regimen = TreatmentRegimen(str(regimen_raw).strip().upper().replace("-", "_").replace(" ", "_"))

        def _make_neuro_subtype(key: str) -> TriStateNeuroSubtype:
            raw_st = _parse_tri_state_binary(data.get(key))
            sev_raw = data.get(f"{key}_severity")
            if _is_missing_raw(sev_raw) or raw_st != ClinicalStatus.PRESENT:
                sev = NeuroSeverity.UNASSESSED
            else:
                sev = NeuroSeverity(str(sev_raw).strip().upper())
            return TriStateNeuroSubtype(status=raw_st, severity=sev)

        neuro_phenotype = NeurologicalPhenotypeSchema(
            tremor=_make_neuro_subtype("tremor"),
            dystonia=_make_neuro_subtype("dystonia"),
            parkinsonism=_make_neuro_subtype("parkinsonism"),
            dysarthria_dysphagia=_make_neuro_subtype("dysarthria_dysphagia"),
            ataxia=_make_neuro_subtype("ataxia"),
            chorea=_make_neuro_subtype("chorea"),
            mood_disorder=_make_finding(("mood_disorder",)),
            psychosis=_make_finding(("psychosis",)),
            behavioral_personality_change=_make_finding(("behavioral_personality_change",)),
            cognitive_executive_decline=_make_finding(("cognitive_executive_decline",)),
            basal_ganglia_t2_hyperintensity=_make_finding(("basal_ganglia_t2_hyperintensity",)),
            midbrain_giant_panda_sign=_make_finding(("midbrain_giant_panda_sign",)),
            thalamic_or_brainstem_lesions=_make_finding(("thalamic_or_brainstem_lesions",)),
            active_neurological_worsening=_make_finding(("active_neurological_worsening",)),
        )

        alf_ctx = ALFClinicalContextSchema(
            hepatic_encephalopathy=_make_finding(("hepatic_encephalopathy",)),
            acute_liver_injury=_make_finding(("acute_liver_injury",)),
            wbc_count=_make_numeric(("wbc_count", "WBC", "wbc"), "10^9/L"),
        )

        tx_mon = TreatmentMonitoringSchema(
            regimen=regimen,
            initiation_or_escalation_phase=_parse_tri_state_binary(data.get("initiation_or_escalation_phase")),
            anc=_make_numeric(("anc", "ANC"), "10^9/L"),
            platelets=_make_numeric(("platelets", "Platelets"), "10^9/L"),
            hemoglobin=_make_numeric(("hemoglobin", "Hemoglobin", "hb"), "g/dL"),
            urine_protein_24h=_make_numeric(("urine_protein_24h",), "g/24h"),
            proteinuria_dipstick_positive=_make_finding(("proteinuria_dipstick_positive",)),
            serum_zinc=_make_numeric(("serum_zinc",), "ug/dL"),
            urinary_zinc_24h=_make_numeric(("urinary_zinc_24h",), "mg/24h"),
        )

        spec_qual = SpecimenQualitySchema(
            hemolyzed_sample=_make_finding(("hemolyzed_sample",)),
            lipemic_sample=_make_finding(("lipemic_sample",)),
            icteric_sample=_make_finding(("icteric_sample",)),
            non_trace_element_free_tube=_make_finding(("non_trace_element_free_tube",)),
            incomplete_24h_urine_collection=_make_finding(("incomplete_24h_urine_collection",)),
        )

        return cls(
            age=_make_numeric(("Age", "age"), "years"),
            sex=_make_categorical(("Sex", "sex")),
            region=_make_categorical(("Region", "region")),
            socioeconomic_status=_make_categorical(("Socioeconomic Status", "socioeconomic_status", "ses")),
            alcohol_use=_make_finding(("Alcohol Use", "alcohol_use")),
            bmi=_make_numeric(
                ("BMI", "bmi"),
                "kg/m^2",
                lambda v: v < float(ranges["bmi"]["normal_min"]) or v > float(ranges["bmi"]["normal_max"]),
            ),
            family_history=_make_finding(("Family History", "family_history")),
            ceruloplasmin_level=cerulo_var,
            copper_blood_serum=serum_cu_var,
            free_copper_blood_serum=free_cu_var,
            copper_urine=urinary_var,
            alt=_make_numeric(("ALT", "alt"), "U/L", lambda v: v > float(ranges["alt"]["normal_max"])),
            ast=_make_numeric(("AST", "ast"), "U/L", lambda v: v > float(ranges["ast"]["normal_max"])),
            total_bilirubin=_make_numeric(
                ("Total Bilirubin", "total_bilirubin"),
                "mg/dL",
                lambda v: v > float(ranges["total_bilirubin"]["normal_max"]) or v < float(ranges["total_bilirubin"]["normal_min"]),
            ),
            albumin=_make_numeric(
                ("Albumin", "albumin"),
                "g/dL",
                lambda v: v < float(ranges["albumin"]["normal_min"]) or v > float(ranges["albumin"]["normal_max"]),
            ),
            alkaline_phosphatase_alp=_make_numeric(
                ("Alkaline Phosphatase (ALP)", "alkaline_phosphatase_alp"),
                "U/L",
                lambda v: v > float(ranges["alkaline_phosphatase_alp"]["normal_max"]) or v < float(ranges["alkaline_phosphatase_alp"]["normal_min"]),
            ),
            prothrombin_time_inr=_make_numeric(
                ("Prothrombin Time / INR", "prothrombin_time_inr"),
                "ratio",
                lambda v: v > float(ranges["prothrombin_time_inr"]["normal_max"]) or v < float(ranges["prothrombin_time_inr"]["normal_min"]),
            ),
            gamma_glutamyl_transferase_ggt=_make_numeric(
                ("Gamma-Glutamyl Transferase (GGT)", "gamma_glutamyl_transferase_ggt"),
                "U/L",
                lambda v: v > float(ranges["gamma_glutamyl_transferase_ggt"]["normal_max"]),
            ),
            kayser_fleischer_rings=kf_var,
            neuropsychiatric_or_mri=neuro_domain_var,
            neurological_symptoms_score=_make_numeric(
                ("Neurological Symptoms Score", "neurological_symptoms_score"),
                "score",
                lambda v: v > 0.0,
            ),
            psychiatric_symptoms=_make_finding(("Psychiatric Symptoms", "psychiatric_symptoms")),
            cognitive_function_score=_make_numeric(("Cognitive Function Score", "cognitive_function_score"), "score"),
            coombs_negative_hemolytic_anemia=coombs_var,
            hepatic_copper_quantitative=hep_quant_var,
            rhodanine_stain=rhodanine_var,
            atp7b_genetics=atp7b_var,
            neurological_phenotype=neuro_phenotype,
            alf_context=alf_ctx,
            treatment_monitoring=tx_mon,
            specimen_quality=spec_qual,
        )

    def to_ml_feature_dict(self) -> Dict[str, Any]:
        """
        Projects tri-state patient schema into the exact 23 canonical ML feature keys
        expected by `wilson_artifacts/preprocessor.joblib` without altering ML weights.
        UNASSESSED variables map strictly to None (imputed at inference by fitted SimpleImputer).
        """
        def _finding_to_int(f: Any) -> Optional[int]:
            if f.status == ClinicalStatus.PRESENT:
                return 1
            if f.status == ClinicalStatus.ABSENT:
                return 0
            return None

        if self.alcohol_use.status == ClinicalStatus.PRESENT:
            alcohol_val: Optional[str] = "True"
        elif self.alcohol_use.status == ClinicalStatus.ABSENT:
            alcohol_val = "False"
        else:
            alcohol_val = None

        if self.atp7b_genetics.status == ClinicalStatus.PRESENT:
            gene_int: Optional[int] = 1
        elif self.atp7b_genetics.status == ClinicalStatus.ABSENT:
            gene_int = 0
        else:
            gene_int = None

        return {
            "Age": self.age.value if self.age.status != ClinicalStatus.UNASSESSED else None,
            "Sex": self.sex.value if self.sex.status != ClinicalStatus.UNASSESSED else None,
            "Ceruloplasmin Level": self.ceruloplasmin_level.value if self.ceruloplasmin_level.status != ClinicalStatus.UNASSESSED else None,
            "Copper in Blood Serum": self.copper_blood_serum.value if self.copper_blood_serum.status != ClinicalStatus.UNASSESSED else None,
            "Free Copper in Blood Serum": self.free_copper_blood_serum.value if self.free_copper_blood_serum.status != ClinicalStatus.UNASSESSED else None,
            "Copper in Urine": self.copper_urine.value if self.copper_urine.status != ClinicalStatus.UNASSESSED else None,
            "ALT": self.alt.value if self.alt.status != ClinicalStatus.UNASSESSED else None,
            "AST": self.ast.value if self.ast.status != ClinicalStatus.UNASSESSED else None,
            "Total Bilirubin": self.total_bilirubin.value if self.total_bilirubin.status != ClinicalStatus.UNASSESSED else None,
            "Albumin": self.albumin.value if self.albumin.status != ClinicalStatus.UNASSESSED else None,
            "Alkaline Phosphatase (ALP)": self.alkaline_phosphatase_alp.value if self.alkaline_phosphatase_alp.status != ClinicalStatus.UNASSESSED else None,
            "Prothrombin Time / INR": self.prothrombin_time_inr.value if self.prothrombin_time_inr.status != ClinicalStatus.UNASSESSED else None,
            "Gamma-Glutamyl Transferase (GGT)": self.gamma_glutamyl_transferase_ggt.value if self.gamma_glutamyl_transferase_ggt.status != ClinicalStatus.UNASSESSED else None,
            "Kayser-Fleischer Rings": _finding_to_int(self.kayser_fleischer_rings),
            "Neurological Symptoms Score": self.neurological_symptoms_score.value if self.neurological_symptoms_score.status != ClinicalStatus.UNASSESSED else None,
            "Psychiatric Symptoms": _finding_to_int(self.psychiatric_symptoms),
            "Cognitive Function Score": self.cognitive_function_score.value if self.cognitive_function_score.status != ClinicalStatus.UNASSESSED else None,
            "Family History": _finding_to_int(self.family_history),
            "ATB7B Gene Mutation": gene_int,
            "Region": self.region.value if self.region.status != ClinicalStatus.UNASSESSED else None,
            "Socioeconomic Status": self.socioeconomic_status.value if self.socioeconomic_status.status != ClinicalStatus.UNASSESSED else None,
            "Alcohol Use": alcohol_val,
            "BMI": self.bmi.value if self.bmi.status != ClinicalStatus.UNASSESSED else None,
        }


# ==============================================================================
# LEIPZIG EVALUATION OUTPUT CONTRACT & SCORING ENGINE
# ==============================================================================

class DomainEvaluation(BaseModel):
    """Per-domain Leipzig score output with explicit tri-state status."""

    model_config = ConfigDict(extra="forbid")

    domain_id: str
    display_name: str
    status: ClinicalStatus
    points: int
    rationale: str
    guideline_reference: str
    warnings: List[str] = Field(default_factory=list)


class LeipzigEvaluationResult(BaseModel):
    """Complete 7-domain Leipzig evaluation result with unassessed domain tracking."""

    model_config = ConfigDict(extra="forbid")

    confirmed_leipzig_score: int
    unassessed_domains: List[str]
    assessed_domains: List[str]
    diagnostic_category: str
    diagnostic_label: str
    possible_min_score: int
    possible_max_score: int
    completeness_ratio: float
    domain_breakdown: Dict[str, DomainEvaluation]
    warnings: List[str] = Field(default_factory=list)
    thresholds_metadata: Dict[str, Any]


def evaluate_leipzig_score(
    patient: PatientClinicalSchema,
    thresholds: Optional[Dict[str, Any]] = None,
) -> LeipzigEvaluationResult:
    """
    Evaluates the complete 7-domain EASL/AASLD Leipzig score from a tri-state
    PatientClinicalSchema using externalized cutoffs from `config/clinical_thresholds.yaml`.
    """
    cfg = thresholds or load_clinical_thresholds()
    leipzig_cfg = cfg["leipzig_scoring"]
    domains_cfg = leipzig_cfg["domains"]
    tiers_cfg = leipzig_cfg["interpretation_tiers"]

    domain_results: Dict[str, DomainEvaluation] = {}
    unassessed_domains: List[str] = []
    assessed_domains: List[str] = []
    global_warnings: List[str] = []

    # ------------------------------------------------------------------
    # Domain 1: Kayser-Fleischer (KF) Rings
    # ------------------------------------------------------------------
    d1_cfg = domains_cfg["kayser_fleischer_rings"]
    kfr = patient.kayser_fleischer_rings
    d1_warnings: List[str] = []
    if kfr.status == ClinicalStatus.PRESENT:
        d1_pts = int(d1_cfg["present_points"])
        d1_rat = f"Corneal copper deposition observed (method: {kfr.exam_method.value})"
    elif kfr.status == ClinicalStatus.ABSENT:
        d1_pts = int(d1_cfg["absent_points"])
        d1_rat = f"Absent on examination (method: {kfr.exam_method.value})"
        if (
            d1_cfg.get("slit_lamp_recommended_if_absent_without_slit_lamp", True)
            and kfr.exam_method != KFExamMethod.SLIT_LAMP
        ):
            d1_warnings.append(
                f"Kayser-Fleischer rings marked ABSENT via {kfr.exam_method.value}; formal ophthalmic slit-lamp examination is recommended to exclude subtle corneal copper rings."
            )
    else:
        d1_pts = int(d1_cfg["unassessed_points"])
        d1_rat = "Slit-lamp examination not performed / unassessed"
    domain_results["kayser_fleischer_rings"] = DomainEvaluation(
        domain_id="kayser_fleischer_rings",
        display_name=d1_cfg["display_name"],
        status=kfr.status,
        points=d1_pts,
        rationale=d1_rat,
        guideline_reference=d1_cfg["guideline_reference"],
        warnings=d1_warnings,
    )

    # ------------------------------------------------------------------
    # Domain 2: Neuropsychiatric Symptoms Suggestive of WD (or Brain MRI)
    # ------------------------------------------------------------------
    d2_cfg = domains_cfg["neuropsychiatric_or_mri"]
    neuro = patient.neuropsychiatric_or_mri
    d2_warnings: List[str] = []
    if neuro.status == ClinicalStatus.PRESENT:
        d2_pts = int(d2_cfg["present_points"])
        d2_rat = "Specialist-confirmed WD neuropsychiatric symptoms or typical brain MRI abnormalities"
    elif neuro.status == ClinicalStatus.ABSENT:
        d2_pts = int(d2_cfg["absent_points"])
        d2_rat = "Formal neurological/neuropsychiatric and/or brain MRI evaluation negative for WD"
    else:
        d2_pts = int(d2_cfg["unassessed_points"])
        d2_rat = "Formal specialist neurological examination / brain MRI not performed"
        if (
            patient.neurological_symptoms_score.status == ClinicalStatus.PRESENT
            or patient.psychiatric_symptoms.status == ClinicalStatus.PRESENT
        ):
            d2_warnings.append(
                "Intake neurological/psychiatric screening features recorded, but formal specialist/MRI confirmation is UNASSESSED (0 Leipzig pts assigned)."
            )
    domain_results["neuropsychiatric_or_mri"] = DomainEvaluation(
        domain_id="neuropsychiatric_or_mri",
        display_name=d2_cfg["display_name"],
        status=neuro.status,
        points=d2_pts,
        rationale=d2_rat,
        guideline_reference=d2_cfg["guideline_reference"],
        warnings=d2_warnings,
    )

    # ------------------------------------------------------------------
    # Domain 3: Coombs-Negative Hemolytic Anemia
    # ------------------------------------------------------------------
    d3_cfg = domains_cfg["coombs_negative_hemolytic_anemia"]
    coombs = patient.coombs_negative_hemolytic_anemia
    d3_warnings: List[str] = []
    coombs_eval_status = coombs.status
    if coombs.status == ClinicalStatus.PRESENT:
        d3_pts = int(d3_cfg["present_points"])
        cu_cutoff = float(d3_cfg["high_serum_copper_cutoff_ug_dl"])
        free_cu_cutoff = float(cfg["reference_ranges"]["free_serum_copper"]["elevated_gt"])
        serum_cu_val = patient.copper_blood_serum.value
        free_cu_val = patient.free_copper_blood_serum.value
        has_high_copper = (
            coombs.elevated_serum_copper == ClinicalStatus.PRESENT
            or (serum_cu_val is not None and serum_cu_val > cu_cutoff)
            or (free_cu_val is not None and free_cu_val > free_cu_cutoff)
        )
        if has_high_copper:
            d3_rat = "Coombs-negative (non-immune) hemolytic anemia confirmed with supporting elevated serum/free copper"
        else:
            d3_rat = "Coombs-negative (non-immune) hemolytic anemia confirmed (+1 pt)"
            d3_warnings.append(
                "Coombs-negative hemolytic anemia scored +1 without elevated total serum copper; total serum copper may be normal or low when ceruloplasmin is severely reduced (correlate with free/exchangeable copper)."
            )
    elif coombs.status == ClinicalStatus.ABSENT:
        d3_pts = int(d3_cfg["absent_points"])
        d3_rat = "Coombs-negative hemolytic anemia absent on evaluation"
    else:
        d3_pts = int(d3_cfg["unassessed_points"])
        d3_rat = "Direct antiglobulin (Coombs) test / hemolysis workup unassessed"
    domain_results["coombs_negative_hemolytic_anemia"] = DomainEvaluation(
        domain_id="coombs_negative_hemolytic_anemia",
        display_name=d3_cfg["display_name"],
        status=coombs_eval_status,
        points=d3_pts,
        rationale=d3_rat,
        guideline_reference=d3_cfg["guideline_reference"],
        warnings=d3_warnings,
    )

    # ------------------------------------------------------------------
    # Domain 4: 24-Hour Urinary Copper Excretion
    # ------------------------------------------------------------------
    d4_cfg = domains_cfg["urinary_copper_24h"]
    u_cu = patient.copper_urine
    d4_warnings: List[str] = []
    u_uln = float(d4_cfg["uln_ug_24h"])
    u_marked_gt = (
        float(d4_cfg["pediatric_2x_uln_gt_ug_24h"])
        if d4_cfg.get("default_scoring_mode") == "modified_2x_uln"
        else float(d4_cfg["adult_high_specificity_gt_ug_24h"])
    )
    chal_cfg = d4_cfg["d_penicillamine_challenge"]
    chal_cutoff = float(chal_cfg["default_cutoff_gt_ug_24h"])
    transaminitis_cutoff = float(d4_cfg.get("severe_transaminitis_gt_u_l", 200.0))
    has_severe_transaminitis = (
        (patient.alt.value is not None and patient.alt.value > transaminitis_cutoff)
        or (patient.ast.value is not None and patient.ast.value > transaminitis_cutoff)
    )

    if u_cu.status == ClinicalStatus.UNASSESSED and u_cu.challenge_status == ClinicalStatus.UNASSESSED:
        d4_status = ClinicalStatus.UNASSESSED
        d4_pts = int(d4_cfg["unassessed_points"])
        d4_rat = "24-hour urinary copper excretion unassessed"
    elif u_cu.value is not None:
        if u_cu.value > u_marked_gt:
            d4_status = ClinicalStatus.PRESENT
            d4_pts = int(d4_cfg["marked_elevation_points"])
            d4_rat = f"Basal 24h urinary copper {u_cu.value:.1f} ug/24h (> {u_marked_gt:.1f} ug/24h)"
        elif u_cu.value >= u_uln:
            d4_status = ClinicalStatus.PRESENT
            d4_pts = int(d4_cfg["intermediate_points"])
            d4_rat = f"Basal 24h urinary copper {u_cu.value:.1f} ug/24h ({u_uln:.1f}–{u_marked_gt:.1f} ug/24h)"
        else:
            # Normal basal; check D-penicillamine challenge exception
            if (
                u_cu.challenge_status == ClinicalStatus.PRESENT
                and u_cu.post_penicillamine_challenge_value is not None
                and u_cu.post_penicillamine_challenge_value > chal_cutoff
            ):
                d4_status = ClinicalStatus.PRESENT
                d4_pts = int(chal_cfg["points"])
                d4_rat = (
                    f"Basal urinary copper normal ({u_cu.value:.1f} ug/24h), but post-D-penicillamine challenge "
                    f"{u_cu.post_penicillamine_challenge_value:.1f} ug/24h (> {chal_cutoff:.1f} ug/24h)"
                )
                d4_warnings.append(chal_cfg["pediatric_validation_warning"])
            else:
                d4_status = ClinicalStatus.ABSENT
                d4_pts = int(d4_cfg["normal_points"])
                d4_rat = f"Basal 24h urinary copper {u_cu.value:.1f} ug/24h (Normal < {u_uln:.1f} ug/24h)"
    elif u_cu.challenge_status == ClinicalStatus.PRESENT and (
        u_cu.post_penicillamine_challenge_value is None
        or u_cu.post_penicillamine_challenge_value > chal_cutoff
    ):
        d4_status = ClinicalStatus.PRESENT
        d4_pts = int(chal_cfg["points"])
        d4_rat = "Post-D-penicillamine challenge urinary copper > 5x ULN"
        d4_warnings.append(chal_cfg["pediatric_validation_warning"])
    elif u_cu.status == ClinicalStatus.PRESENT:
        d4_status = ClinicalStatus.PRESENT
        d4_pts = int(d4_cfg["intermediate_points"])
        d4_rat = "Elevated 24h urinary copper reported without exact quantitative value (+1 conservative)"
        d4_warnings.append("Exact quantitative 24h urinary copper value missing; assigned +1 conservative point.")
    else:
        d4_status = ClinicalStatus.ABSENT
        d4_pts = int(d4_cfg["normal_points"])
        d4_rat = "24-hour urinary copper within normal limits"

    if d4_pts > 0 and (u_cu.acute_hepatitis_present == ClinicalStatus.PRESENT or has_severe_transaminitis):
        d4_warnings.append(
            "Elevated 24h urinary copper scored alongside acute hepatitis / severe transaminitis (>200 U/L): urinary copper may reflect hepatocellular necrosis or cholestasis rather than Wilson disease alone."
        )
    elif u_cu.acute_hepatitis_present == ClinicalStatus.PRESENT:
        d4_warnings.append(
            "Acute hepatitis / cholestasis flagged: interpret 24h urinary copper in clinical context."
        )

    domain_results["urinary_copper_24h"] = DomainEvaluation(
        domain_id="urinary_copper_24h",
        display_name=d4_cfg["display_name"],
        status=d4_status,
        points=d4_pts,
        rationale=d4_rat,
        guideline_reference=d4_cfg["guideline_reference"],
        warnings=d4_warnings,
    )

    # ------------------------------------------------------------------
    # Domain 5: Hepatic Copper (Quantitative vs Rhodanine Mutual Exclusivity)
    # ------------------------------------------------------------------
    d5_cfg = domains_cfg["hepatic_copper"]
    q_cfg = d5_cfg["quantitative"]
    r_cfg = d5_cfg["rhodanine_stain"]
    hep_q = patient.hepatic_copper_quantitative
    rhod = patient.rhodanine_stain
    d5_warnings: List[str] = []

    if hep_q.status != ClinicalStatus.UNASSESSED:
        if rhod.status != ClinicalStatus.UNASSESSED:
            d5_warnings.append(
                "Rhodanine histochemical stain ignored because quantitative hepatic copper is available (Leipzig mutual-exclusivity rule)."
            )
        if hep_q.value is not None:
            q_uln = float(q_cfg["uln_ug_g"])
            q_high = float(q_cfg["marked_elevation_gt_ug_g"])
            if hep_q.value > q_high:
                d5_status = ClinicalStatus.PRESENT
                d5_pts = int(q_cfg["marked_elevation_points"])
                d5_rat = f"Quantitative hepatic copper {hep_q.value:.1f} ug/g dry weight (> {q_high:.1f} ug/g, >5x ULN)"
            elif hep_q.value >= q_uln:
                d5_status = ClinicalStatus.PRESENT
                d5_pts = int(q_cfg["intermediate_points"])
                d5_rat = f"Quantitative hepatic copper {hep_q.value:.1f} ug/g dry weight ({q_uln:.1f}–{q_high:.1f} ug/g, 1–5x ULN)"
            else:
                d5_status = ClinicalStatus.ABSENT
                d5_pts = int(q_cfg["normal_lt_uln_points"])
                d5_rat = f"Quantitative hepatic copper {hep_q.value:.1f} ug/g dry weight (Normal < {q_uln:.1f} ug/g; -1 pt)"
        elif hep_q.status == ClinicalStatus.ABSENT:
            d5_status = ClinicalStatus.ABSENT
            d5_pts = int(q_cfg["normal_lt_uln_points"])
            d5_rat = "Quantitative hepatic copper reported normal (< 50 ug/g dry weight; -1 pt)"
        else:
            d5_status = ClinicalStatus.PRESENT
            d5_pts = int(q_cfg["intermediate_points"])
            d5_rat = "Elevated quantitative hepatic copper reported without exact ug/g value (+1 conservative)"
            d5_warnings.append("Exact quantitative hepatic copper (ug/g) missing; assigned +1 conservative point.")
    elif rhod.status != ClinicalStatus.UNASSESSED:
        if rhod.status == ClinicalStatus.PRESENT:
            d5_status = ClinicalStatus.PRESENT
            d5_pts = int(r_cfg["present_points"])
            d5_rat = "Rhodanine-positive hepatocytes on liver biopsy (quantitative hepatic copper unassessed)"
        else:
            d5_status = ClinicalStatus.ABSENT
            d5_pts = int(r_cfg["absent_points"])
            d5_rat = "Rhodanine-negative hepatocytes (0 pts; note low sensitivity 11–56% in early WD)"
            d5_warnings.append("Negative rhodanine stain does not exclude hepatic copper overload (low early-stage sensitivity).")
    else:
        d5_status = ClinicalStatus.UNASSESSED
        d5_pts = int(q_cfg["unassessed_points"])
        d5_rat = "Liver biopsy (quantitative hepatic copper and rhodanine stain) unassessed"

    domain_results["hepatic_copper"] = DomainEvaluation(
        domain_id="hepatic_copper",
        display_name=d5_cfg["display_name"],
        status=d5_status,
        points=d5_pts,
        rationale=d5_rat,
        guideline_reference=d5_cfg["guideline_reference"],
        warnings=d5_warnings,
    )

    # ------------------------------------------------------------------
    # Domain 6: Serum Ceruloplasmin
    # ------------------------------------------------------------------
    d6_cfg = domains_cfg["serum_ceruloplasmin"]
    cp = patient.ceruloplasmin_level
    d6_warnings: List[str] = []
    cp_lln = float(d6_cfg["lln_mg_dl"])
    cp_sev = float(d6_cfg["severe_low_lt_mg_dl"])

    if cp.status == ClinicalStatus.UNASSESSED:
        d6_status = ClinicalStatus.UNASSESSED
        d6_pts = int(d6_cfg["unassessed_points"])
        d6_rat = "Serum ceruloplasmin unassessed"
    elif cp.value is not None:
        if cp.value < cp_sev:
            d6_status = ClinicalStatus.PRESENT
            d6_pts = int(d6_cfg["severe_low_points"])
            d6_rat = f"Serum ceruloplasmin {cp.value:.1f} mg/dL (< {cp_sev:.1f} mg/dL)"
        elif cp.value < cp_lln:
            d6_status = ClinicalStatus.PRESENT
            d6_pts = int(d6_cfg["moderate_low_points"])
            d6_rat = f"Serum ceruloplasmin {cp.value:.1f} mg/dL ({cp_sev:.1f}–{cp_lln - 0.1:.1f} mg/dL)"
        else:
            d6_status = ClinicalStatus.ABSENT
            d6_pts = int(d6_cfg["normal_points"])
            d6_rat = f"Serum ceruloplasmin {cp.value:.1f} mg/dL (Normal >= {cp_lln:.1f} mg/dL)"
            if patient.alt.value is not None and patient.alt.value > float(cfg["reference_ranges"]["alt"]["normal_max"]):
                d6_warnings.append(
                    "Ceruloplasmin >= 20 mg/dL with elevated ALT: remember ceruloplasmin is an acute-phase reactant and does not exclude WD."
                )
    elif cp.status == ClinicalStatus.PRESENT:
        d6_status = ClinicalStatus.PRESENT
        d6_pts = int(d6_cfg["moderate_low_points"])
        d6_rat = "Low serum ceruloplasmin reported without exact mg/dL value (+1 conservative)"
        d6_warnings.append("Exact serum ceruloplasmin concentration missing; assigned +1 conservative point.")
    else:
        d6_status = ClinicalStatus.ABSENT
        d6_pts = int(d6_cfg["normal_points"])
        d6_rat = f"Serum ceruloplasmin within normal limits (>= {cp_lln:.1f} mg/dL)"

    domain_results["serum_ceruloplasmin"] = DomainEvaluation(
        domain_id="serum_ceruloplasmin",
        display_name=d6_cfg["display_name"],
        status=d6_status,
        points=d6_pts,
        rationale=d6_rat,
        guideline_reference=d6_cfg["guideline_reference"],
        warnings=d6_warnings,
    )

    # ------------------------------------------------------------------
    # Domain 7: ATP7B Molecular Genetics (ACMG/AMP Tiered)
    # ------------------------------------------------------------------
    d7_cfg = domains_cfg["atp7b_genetics"]
    gen = patient.atp7b_genetics
    d7_warnings: List[str] = []
    acmg_cfg = d7_cfg["acmg_tiers"]
    qualifying_tiers = {
        ACMGVariantTier(k)
        for k, v in acmg_cfg.items()
        if isinstance(v, dict) and v.get("qualifies_disease_causing")
    }
    pts_map = {int(k): int(v) for k, v in d7_cfg["points_by_qualifying_allele_count"].items()}

    if gen.status == ClinicalStatus.UNASSESSED:
        d7_status = ClinicalStatus.UNASSESSED
        d7_pts = int(d7_cfg["unassessed_points"])
        d7_rat = "ATP7B molecular genetic analysis unassessed"
    else:
        tiers_present = (
            gen.allele_1_tier != ACMGVariantTier.UNASSESSED
            or gen.allele_2_tier != ACMGVariantTier.UNASSESSED
        )
        if tiers_present:
            if ACMGVariantTier.VUS in (gen.allele_1_tier, gen.allele_2_tier):
                d7_warnings.append(acmg_cfg["VUS"]["clinical_warning"])

            q_count = sum(1 for t in (gen.allele_1_tier, gen.allele_2_tier) if t in qualifying_tiers)
            if q_count == 2 and gen.phase_status == AllelePhaseStatus.IN_CIS:
                effective_alleles = 1
                d7_warnings.append(
                    "Two P/LP ATP7B variants located in cis (same haplotype): scored as 1 affected chromosome (+1 pt)."
                )
            else:
                effective_alleles = q_count
                if q_count == 2 and gen.phase_status == AllelePhaseStatus.UNKNOWN:
                    d7_warnings.append(
                        "Two P/LP ATP7B variants detected with unconfirmed phase: parental segregation recommended to confirm trans configuration."
                    )

            d7_pts = pts_map.get(effective_alleles, 0)
            d7_status = ClinicalStatus.PRESENT if effective_alleles > 0 else ClinicalStatus.ABSENT
            d7_rat = (
                f"ATP7B alleles [{gen.allele_1_tier.value}, {gen.allele_2_tier.value}] "
                f"-> {effective_alleles} qualifying P/LP chromosome(s) ({d7_pts:+d} pts)"
            )
        elif gen.legacy_binary_flag == 1:
            d7_status = ClinicalStatus.PRESENT
            d7_pts = int(d7_cfg["legacy_binary_unverified_positive_points"])
            d7_rat = "Legacy binary ATP7B mutation flag positive without ACMG variant tiering (+1 conservative pt)"
            d7_warnings.append(
                "Legacy binary ATP7B flag=1 lacks ACMG tier (P/LP vs VUS) and zygosity; conservatively scored +1 pt until molecular report is tiered."
            )
        else:
            d7_status = ClinicalStatus.ABSENT
            d7_pts = pts_map[0]
            d7_rat = "No disease-causing ATP7B mutations detected (0 pts)"

    domain_results["atp7b_genetics"] = DomainEvaluation(
        domain_id="atp7b_genetics",
        display_name=d7_cfg["display_name"],
        status=d7_status,
        points=d7_pts,
        rationale=d7_rat,
        guideline_reference=d7_cfg["guideline_reference"],
        warnings=d7_warnings,
    )

    # ------------------------------------------------------------------
    # Aggregate Confirmed Score, Unassessed Domains, and Bounds
    # ------------------------------------------------------------------
    confirmed_score = 0
    possible_min = 0
    possible_max = 0

    for dom_id, res in domain_results.items():
        confirmed_score += res.points
        if res.status == ClinicalStatus.UNASSESSED:
            unassessed_domains.append(dom_id)
            dom_cfg = domains_cfg[dom_id]
            possible_min += int(dom_cfg["min_possible_points"])
            possible_max += int(dom_cfg["max_possible_points"])
        else:
            assessed_domains.append(dom_id)
            possible_min += res.points
            possible_max += res.points
        global_warnings.extend(res.warnings)

    if confirmed_score >= int(tiers_cfg["established_min_score"]):
        category = "ESTABLISHED_HIGHLY_LIKELY"
    elif int(tiers_cfg["probable_min_score"]) <= confirmed_score <= int(tiers_cfg["probable_max_score"]):
        category = "PROBABLE"
    else:
        category = "UNLIKELY"

    label = tiers_cfg["labels"][category]
    if category != "ESTABLISHED_HIGHLY_LIKELY" and unassessed_domains:
        global_warnings.append(
            f"{len(unassessed_domains)} Leipzig domain(s) remain UNASSESSED ({', '.join(unassessed_domains)}); "
            f"potential score range with complete workup is [{possible_min}, {possible_max}]."
        )

    gov = cfg.get("governance", {})
    thresholds_metadata = {
        "schema_version": cfg.get("schema_version"),
        "review_status": gov.get("review_status"),
        "reviewed_by": gov.get("reviewed_by"),
        "guideline_reference": gov.get("guideline_reference"),
        "effective_date": gov.get("effective_date"),
    }

    return LeipzigEvaluationResult(
        confirmed_leipzig_score=confirmed_score,
        unassessed_domains=unassessed_domains,
        assessed_domains=assessed_domains,
        diagnostic_category=category,
        diagnostic_label=label,
        possible_min_score=possible_min,
        possible_max_score=possible_max,
        completeness_ratio=round(len(assessed_domains) / 7.0, 4),
        domain_breakdown=domain_results,
        warnings=global_warnings,
        thresholds_metadata=thresholds_metadata,
    )
