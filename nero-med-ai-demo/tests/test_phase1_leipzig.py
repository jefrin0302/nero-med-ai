"""
tests/test_phase1_leipzig.py

Comprehensive Unit Test Suite for Phase 1 Step 1.1 & Step 1.2:
1. Complete 7-domain EASL/AASLD Leipzig scoring and boundary conditions.
2. ACMG ATP7B variant tiers (P, LP, VUS, LB, B) and cis/trans phase rules.
3. Quantitative hepatic copper (<50 -> -1, 50-250 -> +1, >250 -> +2) vs. rhodanine mutual exclusivity.
4. Coombs-negative hemolytic anemia (+1) without hard gate on elevated total serum copper.
5. Kayser-Fleischer rings exam_method (SLIT_LAMP vs BEDSIDE/UNSPECIFIED warning).
6. 24h urinary copper basal, D-penicillamine challenge pediatric warning, and acute hepatitis/transaminitis warning.
7. Tri-state missingness invariants, possible_min/possible_max score bounds, and Pydantic contradictory-state rejection.
8. Downstream synchronization across clinical_evaluation, rag_system, database.BIOMARKER_SPECS, and lab_import.
"""

import unittest
from pydantic import ValidationError

from clinical_schema import (
    ACMGVariantTier,
    AllelePhaseStatus,
    ClinicalStatus,
    KFExamMethod,
    PatientClinicalSchema,
    TriStateATP7BGeneticVariable,
    TriStateCategoricalVariable,
    TriStateCoombsHemolyticAnemiaVariable,
    TriStateFinding,
    TriStateKayserFleischerVariable,
    TriStateNeuropsychiatricVariable,
    TriStateNumericVariable,
    TriStateUrinaryCopperVariable,
    evaluate_leipzig_score,
    load_clinical_thresholds,
)
from clinical_evaluation import calculate_patient_leipzig_breakdown
from database import BIOMARKER_SPECS
from lab_import import validate_and_coerce_field
from rag_system import calculate_patient_leipzig_score


class TestPhase1LeipzigScoring(unittest.TestCase):
    def setUp(self):
        self.cfg = load_clinical_thresholds()

    def test_thresholds_governance_metadata_present(self):
        gov = self.cfg["governance"]
        self.assertIn("reviewed_by", gov)
        self.assertIn("guideline_reference", gov)
        self.assertIn("effective_date", gov)
        self.assertEqual(self.cfg["leipzig_scoring"]["domains"]["coombs_negative_hemolytic_anemia"]["requires_elevated_serum_copper"], False)

    def test_all_unassessed_tri_state_invariants_and_bounds(self):
        patient = PatientClinicalSchema()
        res = evaluate_leipzig_score(patient, self.cfg)
        self.assertEqual(res.confirmed_leipzig_score, 0)
        self.assertEqual(len(res.unassessed_domains), 7)
        self.assertEqual(len(res.assessed_domains), 0)
        self.assertEqual(res.possible_min_score, -1)
        self.assertEqual(res.possible_max_score, 15)
        self.assertEqual(res.completeness_ratio, 0.0)
        self.assertEqual(res.diagnostic_category, "UNLIKELY")

    def test_possible_bounds_with_all_normal_except_hepatic_copper_unassessed(self):
        patient = PatientClinicalSchema(
            kayser_fleischer_rings=TriStateKayserFleischerVariable(
                status=ClinicalStatus.ABSENT, exam_method=KFExamMethod.SLIT_LAMP
            ),
            neuropsychiatric_or_mri=TriStateNeuropsychiatricVariable(status=ClinicalStatus.ABSENT),
            coombs_negative_hemolytic_anemia=TriStateCoombsHemolyticAnemiaVariable(status=ClinicalStatus.ABSENT),
            copper_urine=TriStateUrinaryCopperVariable(status=ClinicalStatus.ABSENT, value=20.0),
            ceruloplasmin_level=TriStateNumericVariable(status=ClinicalStatus.ABSENT, value=28.0),
            atp7b_genetics=TriStateATP7BGeneticVariable(
                status=ClinicalStatus.ABSENT,
                allele_1_tier=ACMGVariantTier.NONE,
                allele_2_tier=ACMGVariantTier.NONE,
            ),
        )
        res = evaluate_leipzig_score(patient, self.cfg)
        self.assertEqual(res.confirmed_leipzig_score, 0)
        self.assertEqual(res.unassessed_domains, ["hepatic_copper"])
        self.assertEqual(res.possible_min_score, -1)
        self.assertEqual(res.possible_max_score, 2)
        self.assertEqual(res.domain_breakdown["kayser_fleischer_rings"].warnings, [])
        self.assertTrue(any("remain UNASSESSED (hepatic_copper)" in w for w in res.warnings))

    def test_maximum_7_domain_score_is_15(self):
        patient = PatientClinicalSchema(
            kayser_fleischer_rings=TriStateKayserFleischerVariable(
                status=ClinicalStatus.PRESENT, exam_method=KFExamMethod.SLIT_LAMP
            ),
            neuropsychiatric_or_mri=TriStateNeuropsychiatricVariable(status=ClinicalStatus.PRESENT),
            coombs_negative_hemolytic_anemia=TriStateCoombsHemolyticAnemiaVariable(
                status=ClinicalStatus.PRESENT,
                hemolytic_anemia=ClinicalStatus.PRESENT,
                coombs_dat_negative=ClinicalStatus.PRESENT,
                elevated_serum_copper=ClinicalStatus.PRESENT,
            ),
            copper_urine=TriStateUrinaryCopperVariable(status=ClinicalStatus.PRESENT, value=180.0),
            hepatic_copper_quantitative=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=320.0),
            ceruloplasmin_level=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=6.5),
            atp7b_genetics=TriStateATP7BGeneticVariable(
                status=ClinicalStatus.PRESENT,
                allele_1_tier=ACMGVariantTier.PATHOGENIC,
                allele_2_tier=ACMGVariantTier.LIKELY_PATHOGENIC,
                phase_status=AllelePhaseStatus.IN_TRANS,
            ),
        )
        res = evaluate_leipzig_score(patient, self.cfg)
        self.assertEqual(res.confirmed_leipzig_score, 15)
        self.assertEqual(res.unassessed_domains, [])
        self.assertEqual(res.possible_min_score, 15)
        self.assertEqual(res.possible_max_score, 15)
        self.assertEqual(res.diagnostic_category, "ESTABLISHED_HIGHLY_LIKELY")

    def test_hepatic_copper_quantitative_boundaries_and_rhodanine_mutual_exclusivity(self):
        # < 50 -> -1 and ignores positive rhodanine stain
        p_low = PatientClinicalSchema(
            hepatic_copper_quantitative=TriStateNumericVariable(status=ClinicalStatus.ABSENT, value=49.9),
            rhodanine_stain=TriStateFinding(status=ClinicalStatus.PRESENT),
        )
        r_low = evaluate_leipzig_score(p_low, self.cfg)
        self.assertEqual(r_low.domain_breakdown["hepatic_copper"].points, -1)
        self.assertEqual(r_low.confirmed_leipzig_score, -1)
        self.assertNotIn("hepatic_copper", r_low.unassessed_domains)
        self.assertTrue(any("Rhodanine histochemical stain ignored" in w for w in r_low.warnings))

        # 50 - 250 inclusive -> +1
        for val in (50.0, 250.0):
            p_mid = PatientClinicalSchema(
                hepatic_copper_quantitative=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=val),
            )
            self.assertEqual(evaluate_leipzig_score(p_mid, self.cfg).domain_breakdown["hepatic_copper"].points, 1)

        # > 250 -> +2
        p_high = PatientClinicalSchema(
            hepatic_copper_quantitative=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=250.1),
        )
        self.assertEqual(evaluate_leipzig_score(p_high, self.cfg).domain_breakdown["hepatic_copper"].points, 2)

        # Rhodanine fallback when quantitative hepatic copper is UNASSESSED
        p_rhod_pos = PatientClinicalSchema(rhodanine_stain=TriStateFinding(status=ClinicalStatus.PRESENT))
        r_rhod_pos = evaluate_leipzig_score(p_rhod_pos, self.cfg)
        self.assertEqual(r_rhod_pos.domain_breakdown["hepatic_copper"].points, 1)
        self.assertNotIn("hepatic_copper", r_rhod_pos.unassessed_domains)

        p_rhod_neg = PatientClinicalSchema(rhodanine_stain=TriStateFinding(status=ClinicalStatus.ABSENT))
        r_rhod_neg = evaluate_leipzig_score(p_rhod_neg, self.cfg)
        self.assertEqual(r_rhod_neg.domain_breakdown["hepatic_copper"].points, 0)
        self.assertNotIn("hepatic_copper", r_rhod_neg.unassessed_domains)

    def test_acmg_atp7b_variant_tiers_and_phase_rules(self):
        # 2 P/LP in-trans -> +4
        p_trans = PatientClinicalSchema(
            atp7b_genetics=TriStateATP7BGeneticVariable(
                status=ClinicalStatus.PRESENT,
                allele_1_tier=ACMGVariantTier.PATHOGENIC,
                allele_2_tier=ACMGVariantTier.LIKELY_PATHOGENIC,
                phase_status=AllelePhaseStatus.IN_TRANS,
            )
        )
        self.assertEqual(evaluate_leipzig_score(p_trans, self.cfg).domain_breakdown["atp7b_genetics"].points, 4)

        # 2 P/LP in-cis -> +1 + warning
        p_cis = PatientClinicalSchema(
            atp7b_genetics=TriStateATP7BGeneticVariable(
                status=ClinicalStatus.PRESENT,
                allele_1_tier=ACMGVariantTier.PATHOGENIC,
                allele_2_tier=ACMGVariantTier.LIKELY_PATHOGENIC,
                phase_status=AllelePhaseStatus.IN_CIS,
            )
        )
        r_cis = evaluate_leipzig_score(p_cis, self.cfg)
        self.assertEqual(r_cis.domain_breakdown["atp7b_genetics"].points, 1)
        self.assertTrue(any("in cis" in w for w in r_cis.warnings))

        # 1 P/LP + 1 VUS -> +1 + VUS warning
        p_vus = PatientClinicalSchema(
            atp7b_genetics=TriStateATP7BGeneticVariable(
                status=ClinicalStatus.PRESENT,
                allele_1_tier=ACMGVariantTier.PATHOGENIC,
                allele_2_tier=ACMGVariantTier.VUS,
                phase_status=AllelePhaseStatus.SINGLE_ALLELE,
            )
        )
        r_vus = evaluate_leipzig_score(p_vus, self.cfg)
        self.assertEqual(r_vus.domain_breakdown["atp7b_genetics"].points, 1)
        self.assertTrue(any("VUS" in w for w in r_vus.warnings))

        # VUS / LB / B only -> 0 pts and status ABSENT
        for t1, t2 in (
            (ACMGVariantTier.VUS, ACMGVariantTier.VUS),
            (ACMGVariantTier.LIKELY_BENIGN, ACMGVariantTier.BENIGN),
        ):
            p_non = PatientClinicalSchema(
                atp7b_genetics=TriStateATP7BGeneticVariable(
                    status=ClinicalStatus.ABSENT,
                    allele_1_tier=t1,
                    allele_2_tier=t2,
                )
            )
            r_non = evaluate_leipzig_score(p_non, self.cfg)
            self.assertEqual(r_non.domain_breakdown["atp7b_genetics"].points, 0)
            self.assertEqual(r_non.domain_breakdown["atp7b_genetics"].status, ClinicalStatus.ABSENT)

    def test_coombs_hemolytic_anemia_awards_1_with_low_or_normal_total_serum_copper(self):
        patient = PatientClinicalSchema(
            ceruloplasmin_level=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=4.0),
            copper_blood_serum=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=42.0),
            coombs_negative_hemolytic_anemia=TriStateCoombsHemolyticAnemiaVariable(
                status=ClinicalStatus.PRESENT,
                hemolytic_anemia=ClinicalStatus.PRESENT,
                coombs_dat_negative=ClinicalStatus.PRESENT,
                elevated_serum_copper=ClinicalStatus.ABSENT,
            ),
        )
        res = evaluate_leipzig_score(patient, self.cfg)
        self.assertEqual(res.domain_breakdown["coombs_negative_hemolytic_anemia"].points, 1)
        self.assertEqual(res.domain_breakdown["coombs_negative_hemolytic_anemia"].status, ClinicalStatus.PRESENT)
        self.assertTrue(
            any("without elevated total serum copper" in w for w in res.domain_breakdown["coombs_negative_hemolytic_anemia"].warnings)
        )
        # Ceruloplasmin < 10 (+2) + Coombs-negative hemolytic anemia (+1) = 3
        self.assertEqual(res.confirmed_leipzig_score, 3)

    def test_kayser_fleischer_exam_method_slit_lamp_warning(self):
        # ABSENT without SLIT_LAMP -> 0 pts + warning recommending slit-lamp
        for method in (KFExamMethod.BEDSIDE, KFExamMethod.UNSPECIFIED):
            p = PatientClinicalSchema(
                kayser_fleischer_rings=TriStateKayserFleischerVariable(
                    status=ClinicalStatus.ABSENT, exam_method=method
                )
            )
            r = evaluate_leipzig_score(p, self.cfg)
            self.assertEqual(r.domain_breakdown["kayser_fleischer_rings"].points, 0)
            self.assertTrue(
                any("slit-lamp" in w.lower() for w in r.domain_breakdown["kayser_fleischer_rings"].warnings)
            )

        # ABSENT with SLIT_LAMP -> 0 pts and no slit-lamp warning
        p_sl = PatientClinicalSchema(
            kayser_fleischer_rings=TriStateKayserFleischerVariable(
                status=ClinicalStatus.ABSENT, exam_method=KFExamMethod.SLIT_LAMP
            )
        )
        r_sl = evaluate_leipzig_score(p_sl, self.cfg)
        self.assertEqual(r_sl.domain_breakdown["kayser_fleischer_rings"].points, 0)
        self.assertEqual(r_sl.domain_breakdown["kayser_fleischer_rings"].warnings, [])

    def test_urinary_copper_boundaries_challenge_and_transaminitis_warnings(self):
        # Basal boundaries: <40 -> 0, 40-100 -> +1, >100 -> +2
        self.assertEqual(
            evaluate_leipzig_score(
                PatientClinicalSchema(copper_urine=TriStateUrinaryCopperVariable(status=ClinicalStatus.ABSENT, value=39.9)),
                self.cfg,
            ).domain_breakdown["urinary_copper_24h"].points,
            0,
        )
        for v in (40.0, 100.0):
            self.assertEqual(
                evaluate_leipzig_score(
                    PatientClinicalSchema(copper_urine=TriStateUrinaryCopperVariable(status=ClinicalStatus.PRESENT, value=v)),
                    self.cfg,
                ).domain_breakdown["urinary_copper_24h"].points,
                1,
            )
        self.assertEqual(
            evaluate_leipzig_score(
                PatientClinicalSchema(copper_urine=TriStateUrinaryCopperVariable(status=ClinicalStatus.PRESENT, value=100.1)),
                self.cfg,
            ).domain_breakdown["urinary_copper_24h"].points,
            2,
        )

        # D-penicillamine challenge (+2 at >200) -> flags pediatric validation warning
        p_chal = PatientClinicalSchema(
            copper_urine=TriStateUrinaryCopperVariable(
                status=ClinicalStatus.ABSENT,
                value=25.0,
                challenge_status=ClinicalStatus.PRESENT,
                post_penicillamine_challenge_value=260.0,
            )
        )
        r_chal = evaluate_leipzig_score(p_chal, self.cfg)
        self.assertEqual(r_chal.domain_breakdown["urinary_copper_24h"].points, 2)
        self.assertTrue(
            any("pediatric" in w.lower() for w in r_chal.domain_breakdown["urinary_copper_24h"].warnings)
        )

        # Elevated urinary copper with severe transaminitis (ALT > 200) -> warning attached
        p_hep = PatientClinicalSchema(
            copper_urine=TriStateUrinaryCopperVariable(status=ClinicalStatus.PRESENT, value=120.0),
            alt=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=450.0),
        )
        r_hep = evaluate_leipzig_score(p_hep, self.cfg)
        self.assertEqual(r_hep.domain_breakdown["urinary_copper_24h"].points, 2)
        self.assertTrue(
            any("acute hepatitis" in w.lower() or "transaminitis" in w.lower() for w in r_hep.domain_breakdown["urinary_copper_24h"].warnings)
        )

    def test_ceruloplasmin_and_neuropsychiatric_screening_isolation(self):
        # Ceruloplasmin boundaries: <10 -> +2, 10-19.9 -> +1, >=20 -> 0
        self.assertEqual(
            evaluate_leipzig_score(
                PatientClinicalSchema(ceruloplasmin_level=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=9.9)),
                self.cfg,
            ).domain_breakdown["serum_ceruloplasmin"].points,
            2,
        )
        self.assertEqual(
            evaluate_leipzig_score(
                PatientClinicalSchema(ceruloplasmin_level=TriStateNumericVariable(status=ClinicalStatus.PRESENT, value=10.0)),
                self.cfg,
            ).domain_breakdown["serum_ceruloplasmin"].points,
            1,
        )
        self.assertEqual(
            evaluate_leipzig_score(
                PatientClinicalSchema(ceruloplasmin_level=TriStateNumericVariable(status=ClinicalStatus.ABSENT, value=20.0)),
                self.cfg,
            ).domain_breakdown["serum_ceruloplasmin"].points,
            0,
        )

        # High raw Neurological Symptoms Score does NOT confer Domain 2 points if neuropsychiatric_or_mri is UNASSESSED
        p_screen = PatientClinicalSchema.from_legacy_dict(
            {"Neurological Symptoms Score": 8.0, "Psychiatric Symptoms": 1},
            thresholds=self.cfg,
        )
        r_screen = evaluate_leipzig_score(p_screen, self.cfg)
        self.assertEqual(r_screen.domain_breakdown["neuropsychiatric_or_mri"].points, 0)
        self.assertIn("neuropsychiatric_or_mri", r_screen.unassessed_domains)

    def test_pydantic_rejects_contradictory_tri_state_inputs(self):
        with self.assertRaises(ValidationError):
            TriStateNumericVariable(status=ClinicalStatus.UNASSESSED, value=12.0)

        with self.assertRaises(ValidationError):
            TriStateCategoricalVariable(status=ClinicalStatus.UNASSESSED, value="Male")

        with self.assertRaises(ValidationError):
            TriStateCategoricalVariable(status=ClinicalStatus.PRESENT, value=None)

        with self.assertRaises(ValidationError):
            TriStateATP7BGeneticVariable(
                status=ClinicalStatus.UNASSESSED,
                allele_1_tier=ACMGVariantTier.PATHOGENIC,
            )

        with self.assertRaises(ValidationError):
            TriStateATP7BGeneticVariable(
                status=ClinicalStatus.ABSENT,
                allele_1_tier=ACMGVariantTier.LIKELY_PATHOGENIC,
            )

        with self.assertRaises(ValidationError):
            TriStateATP7BGeneticVariable(
                status=ClinicalStatus.PRESENT,
                allele_1_tier=ACMGVariantTier.VUS,
                allele_2_tier=ACMGVariantTier.BENIGN,
            )

        with self.assertRaises(ValidationError):
            TriStateCoombsHemolyticAnemiaVariable(
                status=ClinicalStatus.PRESENT,
                coombs_dat_negative=ClinicalStatus.ABSENT,
            )

    def test_ml_23_feature_projection_and_legacy_adapter(self):
        patient = PatientClinicalSchema.from_legacy_dict(
            {
                "Age": 28.0,
                "Sex": "Male",
                "Ceruloplasmin Level": None,
                "ATB7B Gene Mutation": None,
            },
            thresholds=self.cfg,
        )
        ml_dict = patient.to_ml_feature_dict()
        self.assertEqual(len(ml_dict), 23)
        self.assertEqual(ml_dict["Age"], 28.0)
        self.assertEqual(ml_dict["Sex"], "Male")
        self.assertIsNone(ml_dict["Ceruloplasmin Level"])
        self.assertIsNone(ml_dict["ATB7B Gene Mutation"])

    def test_downstream_synchronization(self):
        # 1. clinical_evaluation.calculate_patient_leipzig_breakdown
        payload = {
            "Ceruloplasmin Level": 8.0,
            "Copper in Urine": 125.0,
            "Kayser-Fleischer Rings": 0,
            "kf_exam_method": "BEDSIDE",
            "coombs_negative_hemolytic_anemia": "PRESENT",
            "copper_blood_serum": 50.0,
        }
        breakdown = calculate_patient_leipzig_breakdown(payload)
        self.assertEqual(breakdown["confirmed_leipzig_score"], 5)  # +2 cp +2 urine +1 coombs
        self.assertEqual(breakdown["total_score"], 5)
        self.assertIn("hepatic_copper", breakdown["unassessed_domains"])
        self.assertIn("atp7b_genetics", breakdown["unassessed_domains"])
        self.assertIn("neuropsychiatric_or_mri", breakdown["unassessed_domains"])
        self.assertTrue(any("slit-lamp" in w.lower() for w in breakdown["warnings"]))

        # 2. rag_system.calculate_patient_leipzig_score delegates to evaluate_leipzig_score
        rag_text = calculate_patient_leipzig_score(payload)
        self.assertIn("Confirmed Leipzig Score from Assessed Domains: 5 points", rag_text)
        self.assertIn("Unassessed Domains:", rag_text)

        # 3. database.BIOMARKER_SPECS matches config/clinical_thresholds.yaml
        alt_spec = next(s for s in BIOMARKER_SPECS if s[1] == "alt")
        alt_cfg = self.cfg["reference_ranges"]["alt"]
        self.assertEqual(alt_spec[3], f"{alt_cfg['normal_min']} – {alt_cfg['normal_max']}")

        # 4. lab_import reads physiological bounds from YAML (e.g., Copper in Urine up to 2000)
        val, err = validate_and_coerce_field("Copper in Urine", 1500.0)
        self.assertIsNone(err)
        self.assertEqual(val, 1500.0)
        _, err_bad = validate_and_coerce_field("Copper in Urine", 2500.0)
        self.assertIsNotNone(err_bad)


if __name__ == "__main__":
    unittest.main()
