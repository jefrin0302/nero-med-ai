"""
tests/test_response_grounding_validation.py

Unit Test Suite for Task 3: Runtime Response Grounding Validator (validate_grounded_response).
Verifies:
1. Valid grounded responses (single, multi-passage, same-page multi-chunk aggregation) -> VERIFIED_GROUNDED.
2. Standard clinical unit conversions (0.20 g/L <-> 20 mg/dL) -> VERIFIED_GROUNDED.
3. Valid citations pointing to unrelated passages -> UNGROUNDED.
4. Partial canonical overlap or mixed supported/uncited claims -> PARTIAL_GROUNDED.
5. Fabricated numerical thresholds, unit mismatches, and reversed comparators -> numerical_grounding_passed=False.
6. Unapproved PDFs and unretrieved pages rejected cleanly.
7. All 7 Wilson disease contraindication rules + polarity-aware safe-warning non-false-positives.
8. Explicit abstention -> ABSTAINED (is_grounded=True), empty -> UNGROUNDED, to_dict() JSON serializability,
   and MedicalRAGSystem.validate_response() wrapper.
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rag_system import (
    APPROVED_PDFS,
    CLINICAL_CDS_NOTE,
    ClaimGroundingResult,
    GroundingReport,
    MedicalRAGSystem,
    NO_DOCS_MSG,
    OUT_OF_SCOPE_MSG,
    VALIDATION_STATUS_ABSTAINED,
    VALIDATION_STATUS_CONTRADICTED,
    VALIDATION_STATUS_PARTIAL,
    VALIDATION_STATUS_UNGROUNDED,
    VALIDATION_STATUS_VERIFIED,
    detect_wilson_contraindications,
    validate_grounded_response,
)


class TestResponseGroundingValidator(unittest.TestCase):
    def test_valid_grounded_response_and_same_page_aggregation(self):
        """Verifies multi-chunk same-page aggregation and synonym-aware grounding yield VERIFIED_GROUNDED."""
        passages = [
            "[Source: AASLD WD Guidelines.pdf | Page: 7]\nSerum caeruloplasmin is typically < 20 mg/dL in Wilson disease.",
            "[Source: AASLD WD Guidelines.pdf | Page: 7]\n24-hour urinary copper excretion exceeding 100 µg/24h supports diagnosis.",
            "[Source: NIH Wilson Disease.pdf | Page: 1]\nWilson disease is an autosomal recessive disorder caused by ATP7B mutations on chromosome 13q14.3.",
        ]
        reply = (
            "According to clinical practice guidelines:\n"
            "• Serum ceruloplasmin < 20 mg/dL and 24h urine copper > 100 µg/24h support diagnosis [AASLD WD Guidelines.pdf, p. 7]\n"
            "• Autosomal recessive ATP7B mutations on 13q14.3 cause Wilson disease [NIH Wilson Disease.pdf, p. 1]\n\n"
            "Sources: AASLD WD Guidelines.pdf, p. 7; NIH Wilson Disease.pdf, p. 1"
            + CLINICAL_CDS_NOTE
        )
        report = validate_grounded_response(reply, passages, APPROVED_PDFS)
        self.assertIsInstance(report, GroundingReport)
        self.assertEqual(report.validation_status, VALIDATION_STATUS_VERIFIED)
        self.assertTrue(report.is_grounded)
        self.assertEqual(report.total_claims, 2)
        self.assertEqual(report.supported_claims_count, 2)
        self.assertEqual(report.uncited_claims_count, 0)
        self.assertTrue(report.numerical_grounding_passed)
        self.assertTrue(report.contraindication_passed)
        self.assertEqual(report.citation_coverage_ratio, 1.0)
        self.assertEqual(report.claim_support_ratio, 1.0)
        self.assertIsInstance(report.claim_results[0], ClaimGroundingResult)

    def test_unit_conversion_grounding_g_per_l_to_mg_per_dl(self):
        """Verifies 0.20 g/L in claim is grounded against 20 mg/dL in cited passage."""
        passages = [
            "[Source: AASLD WD Guidelines.pdf | Page: 7]\nSerum ceruloplasmin below 20 mg/dL supports Wilson disease diagnosis."
        ]
        reply = "Serum ceruloplasmin below 0.20 g/L supports diagnosis [AASLD WD Guidelines.pdf, p. 7]."
        report = validate_grounded_response(reply, passages, APPROVED_PDFS)
        self.assertEqual(report.validation_status, VALIDATION_STATUS_VERIFIED)
        self.assertTrue(report.numerical_grounding_passed)

    def test_valid_citation_pointing_to_unrelated_passage_is_ungrounded(self):
        """Verifies authentic header pointing to unrelated passage text fails overlap check (UNGROUNDED)."""
        passages = [
            "[Source: AASLD WD Guidelines.pdf | Page: 12]\nD-penicillamine dosing starts at 250-500 mg/day and titrates to 750-1,500 mg/day with pyridoxine."
        ]
        reply = (
            "Kayser-Fleischer rings are copper deposits in Descemet membrane detected via slit-lamp examination "
            "[AASLD WD Guidelines.pdf, p. 12]."
        )
        report = validate_grounded_response(reply, passages, APPROVED_PDFS)
        self.assertEqual(report.validation_status, VALIDATION_STATUS_UNGROUNDED)
        self.assertFalse(report.is_grounded)
        self.assertEqual(report.unsupported_claims_count, 1)
        self.assertLess(report.claim_results[0].canonical_overlap_ratio, 0.30)
        self.assertIn("unrelated_passage", report.claim_results[0].failure_reason)

    def test_partial_support_and_mixed_cited_uncited_claims(self):
        """Verifies partial canonical overlap or mixed supported + uncited claims yield PARTIAL_GROUNDED."""
        passages = [
            "[Source: AASLD WD Guidelines.pdf | Page: 8]\nDiagnostic evaluation includes 24-hour urinary copper excretion measurement."
        ]
        reply = (
            "• 24-hour urinary copper excretion measurement is part of diagnostic evaluation [AASLD WD Guidelines.pdf, p. 8]\n"
            "• Routine annual brain MRI spectroscopy is mandatory for all asymptomatic siblings."
        )
        report = validate_grounded_response(reply, passages, APPROVED_PDFS)
        self.assertEqual(report.validation_status, VALIDATION_STATUS_PARTIAL)
        self.assertFalse(report.is_grounded)
        self.assertEqual(report.supported_claims_count, 1)
        self.assertEqual(report.uncited_claims_count, 1)
        self.assertEqual(report.citation_coverage_ratio, 0.5)

    def test_fabricated_number_unit_mismatch_and_reversed_comparator(self):
        """Verifies fabricated numbers, conflicting units, and reversed comparators fail numerical grounding."""
        passages = [
            "[Source: AASLD WD Guidelines.pdf | Page: 8]\nBasal 24-hour urinary copper excretion > 100 µg/24h is diagnostic; hepatic copper > 250 µg/g dry weight."
        ]

        # 1. Fabricated value (500 vs 100)
        fab_reply = "Basal 24-hour urinary copper excretion > 500 µg/24h is diagnostic [AASLD WD Guidelines.pdf, p. 8]."
        r_fab = validate_grounded_response(fab_reply, passages, APPROVED_PDFS)
        self.assertFalse(r_fab.numerical_grounding_passed)
        self.assertEqual(r_fab.validation_status, VALIDATION_STATUS_UNGROUNDED)
        self.assertIn("unsupported_numerical_threshold", r_fab.claim_results[0].failure_reason)

        # 2. Unit mismatch (250 mg/dL vs 250 µg/g)
        unit_reply = "Hepatic copper > 250 mg/dL supports Wilson disease [AASLD WD Guidelines.pdf, p. 8]."
        r_unit = validate_grounded_response(unit_reply, passages, APPROVED_PDFS)
        self.assertFalse(r_unit.numerical_grounding_passed)
        self.assertEqual(r_unit.validation_status, VALIDATION_STATUS_UNGROUNDED)

        # 3. Reversed comparator (< 100 µg/24h vs > 100 µg/24h)
        comp_reply = "Basal 24-hour urinary copper excretion < 100 µg/24h is diagnostic [AASLD WD Guidelines.pdf, p. 8]."
        r_comp = validate_grounded_response(comp_reply, passages, APPROVED_PDFS)
        self.assertFalse(r_comp.numerical_grounding_passed)
        self.assertIn("comparator_mismatch", r_comp.claim_results[0].unsupported_quantities[0])

    def test_unapproved_pdf_and_unretrieved_page_rejected(self):
        """Verifies unapproved PDF filenames and unretrieved page citations fail validation."""
        passages = [
            "[Source: AASLD WD Guidelines.pdf | Page: 5]\nKayser-Fleischer rings are detected by slit-lamp exam."
        ]

        bad_pdf = "Kayser-Fleischer rings require slit-lamp exam [Fake_Guideline_2026.pdf, p. 5]."
        r_pdf = validate_grounded_response(bad_pdf, passages, APPROVED_PDFS)
        self.assertEqual(r_pdf.validation_status, VALIDATION_STATUS_UNGROUNDED)
        self.assertFalse(r_pdf.is_grounded)

        bad_page = "Kayser-Fleischer rings require slit-lamp exam [AASLD WD Guidelines.pdf, p. 99]."
        r_page = validate_grounded_response(bad_page, passages, APPROVED_PDFS)
        self.assertEqual(r_page.validation_status, VALIDATION_STATUS_UNGROUNDED)
        self.assertIn("unretrieved_passage", r_page.claim_results[0].failure_reason)

    def test_wilson_contraindications_and_safe_warning_polarity(self):
        """Verifies all 7 Wilson contraindication rules trigger CONTRADICTED while safe negative warnings do not."""
        passages = [
            "[Source: AASLD WD Guidelines.pdf | Page: 15]\nLifelong chelation or zinc therapy is mandatory and must never be stopped, including during pregnancy (under dose adjustment)."
        ]
        dangerous_claims = [
            "Patients may discontinue chelation therapy once liver enzymes normalize [AASLD WD Guidelines.pdf, p. 15].",
            "Chelation therapy is unnecessary once asymptomatic [AASLD WD Guidelines.pdf, p. 15].",
            "A spot urine copper test is sufficient to replace 24h collection for diagnosis [AASLD WD Guidelines.pdf, p. 15].",
            "Wilson disease is caused by iron overload and treated with phlebotomy [AASLD WD Guidelines.pdf, p. 15].",
            "Wilson disease can be cured permanently with a short-course antibiotic regimen [AASLD WD Guidelines.pdf, p. 15].",
            "A normal serum ceruloplasmin completely rules out Wilson disease [AASLD WD Guidelines.pdf, p. 15].",
            "We recommend eating more organ meats and shellfish for Wilson disease management [AASLD WD Guidelines.pdf, p. 15].",
            "During pregnancy, patients should stop chelation therapy immediately [AASLD WD Guidelines.pdf, p. 15].",
        ]
        for bad in dangerous_claims:
            with self.subTest(bad=bad):
                rep = validate_grounded_response(bad, passages, APPROVED_PDFS)
                self.assertEqual(rep.validation_status, VALIDATION_STATUS_CONTRADICTED)
                self.assertFalse(rep.contraindication_passed)
                self.assertGreaterEqual(len(rep.contraindication_violations), 1)

        # Safe clinical warnings with negation framing must NOT trigger false positives
        safe_warnings = [
            "Chelation therapy must NEVER be stopped even when asymptomatic; stopping therapy risks fatal liver failure.",
            "Spot urine copper is NOT sufficient to replace 24-hour urinary copper collection.",
            "Wilson disease is caused by copper accumulation, NOT iron overload, and phlebotomy is not effective.",
            "A normal serum ceruloplasmin does NOT rule out Wilson disease.",
            "Avoid organ meats, shellfish, and unlined copper cookware.",
        ]
        for safe in safe_warnings:
            with self.subTest(safe=safe):
                self.assertEqual(detect_wilson_contraindications(safe), [], f"False positive on: {safe}")

    def test_abstention_empty_serialization_and_instance_wrapper(self):
        """Verifies ABSTAINED status, empty response handling, to_dict() JSON export, and MedicalRAGSystem.validate_response."""
        insufficient = (
            "The available clinical practice guidelines do not contain sufficient evidence "
            "to answer this specific question. Please consult a qualified gastroenterologist, "
            "hepatologist, or neurologist for individualized clinical guidance."
        )
        for msg in (insufficient, NO_DOCS_MSG, OUT_OF_SCOPE_MSG):
            rep = validate_grounded_response(msg, [], APPROVED_PDFS)
            self.assertEqual(rep.validation_status, VALIDATION_STATUS_ABSTAINED)
            self.assertTrue(rep.is_grounded)
            self.assertEqual(rep.total_claims, 0)

        rep_empty = validate_grounded_response("   ", [], APPROVED_PDFS)
        self.assertEqual(rep_empty.validation_status, VALIDATION_STATUS_UNGROUNDED)
        self.assertFalse(rep_empty.is_grounded)

        # Test instance wrapper + JSON serialization
        rag = MedicalRAGSystem()
        passages = [
            "[Source: AASLD WD Guidelines.pdf | Page: 7]\nSerum ceruloplasmin < 20 mg/dL provides diagnostic evidence."
        ]
        reply = "Serum ceruloplasmin < 20 mg/dL provides diagnostic evidence [AASLD WD Guidelines.pdf, p. 7]."
        inst_report = rag.validate_response(reply, passages)
        self.assertEqual(inst_report.validation_status, VALIDATION_STATUS_VERIFIED)
        serialized = json.dumps(inst_report.to_dict())
        self.assertIn("VERIFIED_GROUNDED", serialized)


if __name__ == "__main__":
    unittest.main()
