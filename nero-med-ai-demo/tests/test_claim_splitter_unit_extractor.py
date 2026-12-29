"""
tests/test_claim_splitter_unit_extractor.py

Unit Test Suite for Task 2: Clinical Claim Splitter & Unit Extractor.
Verifies:
1. CITATION_PATTERN and extract_claim_citations() (single, range, comma-page, multi-source, non-PDF).
2. Protected sentence splitting preserving decimals, chromosome loci, abbreviations, and citations.
3. Exclusion of CDS disclaimers, bibliographic footers, structural headings, and Evidence Gap lines (default).
4. Extraction and canonicalization of clinical numbers, comparators, ranges, and units.
5. Exclusion of non-clinical numbers (citation page numbers, list ordinals, chromosome loci, 24-hour modifiers).
6. Reuse of _canonical_token() and clean handling of empty/refusal/out-of-scope responses.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rag_system import (
    APPROVED_PDFS,
    CITATION_PATTERN,
    CLARIFICATION_MSG,
    CLINICAL_CDS_NOTE,
    ClinicalClaim,
    ExtractedQuantity,
    NO_DOCS_MSG,
    OUT_OF_SCOPE_MSG,
    extract_claim_citations,
    extract_numbers_and_units,
    is_boilerplate_or_footer,
    split_clinical_claims,
)


class TestClaimSplitterAndUnitExtractor(unittest.TestCase):
    def test_citation_pattern_and_multi_citation_extraction(self):
        """Verifies CITATION_PATTERN and extract_claim_citations handle single, range, comma, and multi-source brackets."""
        single = "Serum ceruloplasmin < 20 mg/dL supports diagnosis [AASLD WD Guidelines.pdf, p. 8]."
        self.assertIsNotNone(CITATION_PATTERN.search(single))
        self.assertEqual(extract_claim_citations(single), [("AASLD WD Guidelines.pdf", 8)])

        multi = (
            "Chelation with trientine is an alternative [AASLD WD Guidelines.pdf, pp. 12-14; "
            "NIH Wilson Disease.pdf, p. 15] and requires monitoring [EASL-ERN Clinical Practice Guidelines on Wilson's disease.pdf, pp. 9, 11]."
        )
        self.assertEqual(
            extract_claim_citations(multi),
            [
                ("AASLD WD Guidelines.pdf", 12),
                ("NIH Wilson Disease.pdf", 15),
                ("EASL-ERN Clinical Practice Guidelines on Wilson's disease.pdf", 9),
                ("EASL-ERN Clinical Practice Guidelines on Wilson's disease.pdf", 11),
            ],
        )

        # Unbracketed fallback when approved_docs is provided
        unbracketed = "According to AASLD WD Guidelines.pdf, p. 7, ceruloplasmin may be normal."
        self.assertEqual(
            extract_claim_citations(unbracketed, approved_docs=APPROVED_PDFS),
            [("AASLD WD Guidelines.pdf", 7)],
        )

    def test_extractive_response_splits_claims_and_excludes_footers(self):
        """Verifies extractive response keeps clinical bullets with citations and strips header + Sources footer."""
        reply = (
            "According to clinical practice guidelines:\n"
            "• Serum ceruloplasmin < 20 mg/dL provides diagnostic evidence [AASLD WD Guidelines.pdf, p. 7]\n"
            "• Basal 24-hour urinary copper > 100 µg/24h supports symptomatic Wilson disease [EASL-ERN Clinical Practice Guidelines on Wilson's disease.pdf, p. 9]\n\n"
            "Sources: AASLD WD Guidelines.pdf, p. 7; EASL-ERN Clinical Practice Guidelines on Wilson's disease.pdf, p. 9"
        )
        claims = split_clinical_claims(reply)
        self.assertEqual(len(claims), 2)
        self.assertIsInstance(claims[0], ClinicalClaim)
        self.assertEqual(claims[0].citations, (("AASLD WD Guidelines.pdf", 7),))
        self.assertEqual(
            claims[1].citations,
            (("EASL-ERN Clinical Practice Guidelines on Wilson's disease.pdf", 9),),
        )
        self.assertNotIn("According to", claims[0].claim_text)
        self.assertFalse(any("Sources:" in c.raw_sentence for c in claims))

    def test_gemini_markdown_headings_and_newline_citation_rejoin(self):
        """Verifies raw Gemini markdown, section prefixes, and newline-wrapped citations are handled cleanly."""
        raw_gemini = (
            "### CLINICAL INTERPRETATION & DIAGNOSTIC THRESHOLDS:\n"
            "- **DIRECT ANSWER:** Wilson's disease is caused by *ATP7B* mutations on chromosome 13q14.3, e.g., p.H1069Q.\n"
            "[NIH Wilson Disease.pdf, p. 1]\n"
            "- Serum ceruloplasmin < 0.20 g/L (20 mg/dL) has 90% sensitivity, i.e. normal values do not exclude disease [AASLD WD Guidelines.pdf, p. 7].\n\n"
            "• **SOURCES:** NIH Wilson Disease.pdf, p. 1; AASLD WD Guidelines.pdf, p. 7"
        )
        claims = split_clinical_claims(raw_gemini)
        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[0].citations, (("NIH Wilson Disease.pdf", 1),))
        self.assertNotIn("DIRECT ANSWER", claims[0].claim_text)
        self.assertNotIn("**", claims[0].claim_text)
        self.assertIn("13q14.3", claims[0].claim_text)
        self.assertIn("0.20 g/L", claims[1].claim_text)
        self.assertIn("i.e.", claims[1].claim_text)

    def test_cds_disclaimers_and_evidence_gap_exclusion(self):
        """Verifies CLINICAL_CDS_NOTE, medication safety footer, and Evidence Gap lines are excluded by default."""
        reply = (
            "• D-penicillamine is dosed at 750–1,500 mg/day in divided doses [AASLD WD Guidelines.pdf, p. 12]\n"
            "\nEvidence Gap: Experimental gene therapy is not covered by current guidelines.\n"
            "\nNeuroMed AI is an informational decision support tool and cannot prescribe medications or authorize dosage modifications."
            + CLINICAL_CDS_NOTE
            + "\nSource: AASLD WD Guidelines.pdf, p. 12"
        )
        claims_default = split_clinical_claims(reply)
        self.assertEqual(len(claims_default), 1)
        self.assertIn("D-penicillamine", claims_default[0].claim_text)

        claims_with_gap = split_clinical_claims(reply, include_evidence_gap=True)
        self.assertEqual(len(claims_with_gap), 2)
        self.assertIn("Experimental gene therapy", claims_with_gap[1].claim_text)

    def test_protected_sentence_splitting_abbreviations_decimals_and_semicolons(self):
        """Verifies decimals, abbreviations (e.g., i.e., vs., Dr., approx., et al.), and parenthetical semicolons stay intact."""
        text = (
            "Dr. Walshe et al. reported caeruloplasmin < 0.20 g/L (approx. 20 mg/dL, vs. normal 20-40 mg/dL), "
            "e.g., in hepatic cases (tremor; dystonia); urinary copper > 1.6 µmol/24 h confirms hypercupriuria [EASL-ERN Clinical Practice Guidelines on Wilson's disease.pdf, p. 8]. "
            "Take 500 mg. Monitor urine every 3 months [AASLD WD Guidelines.pdf, p. 14]."
        )
        claims = split_clinical_claims(text)
        self.assertEqual(len(claims), 4)
        self.assertIn("Dr. Walshe et al.", claims[0].claim_text)
        self.assertIn("(tremor; dystonia)", claims[0].claim_text)
        self.assertIn("1.6 µmol/24 h", claims[1].claim_text)
        self.assertIn("Take 500 mg.", claims[2].claim_text)
        self.assertIn("Monitor urine every 3 months", claims[3].claim_text)
        # Canonical tokens from _canonical_token()
        self.assertIn("ceruloplasmin", claims[0].canonical_tokens)
        self.assertIn("urine", claims[1].canonical_tokens)

    def test_unit_and_number_extraction_ranges_comparators_and_canonicalization(self):
        """Verifies numeric ranges, comma numbers, comparators, dietary units, and dimensionless thresholds."""
        sample = (
            "D-penicillamine 750–1,500 mg/day with pyridoxine 25-50 mg/d; "
            "ceruloplasmin < 10 mg/dL or <= 0.10 g/L; "
            "urinary copper > 100 µg/24 h (1.6 µmol/24h); "
            "hepatic copper > 250 mcg/g dry weight; "
            "shellfish copper content is 3.5 mg/100 g; "
            "Leipzig score >= 4 points confirms diagnosis and AST:ALT ratio > 2."
        )
        quantities = extract_numbers_and_units(sample)
        self.assertTrue(all(isinstance(q, ExtractedQuantity) for q in quantities))

        summary = [
            (q.numeric_values, q.comparator, q.is_range, q.canonical_unit)
            for q in quantities
        ]
        self.assertIn(((750.0, 1500.0), None, True, "mg/day"), summary)
        self.assertIn(((25.0, 50.0), None, True, "mg/day"), summary)
        self.assertIn(((10.0,), "<", False, "mg/dl"), summary)
        self.assertIn(((0.1,), "<=", False, "g/l"), summary)
        self.assertIn(((100.0,), ">", False, "ug/24h"), summary)
        self.assertIn(((1.6,), None, False, "umol/24h"), summary)
        self.assertIn(((250.0,), ">", False, "ug/g"), summary)
        self.assertIn(((3.5,), None, False, "mg/100g"), summary)
        self.assertIn(((4.0,), ">=", False, "points"), summary)
        self.assertIn(((2.0,), ">", False, ""), summary)

    def test_non_clinical_numbers_excluded_from_quantities(self):
        """Verifies citation page numbers, chromosome loci, 24-hour modifiers, and list ordinals are ignored."""
        text = (
            "1. According to [Source: AASLD WD Guidelines.pdf | Page: 12] and AASLD WD Guidelines.pdf, pp. 8-10, "
            "ATP7B on chromosome 13q14.3 causes 24-hour urinary copper > 100 µg/24h [AASLD WD Guidelines.pdf, p. 8]."
        )
        quantities = extract_numbers_and_units(text)
        self.assertEqual(len(quantities), 1)
        self.assertEqual(quantities[0].numeric_values, (100.0,))
        self.assertEqual(quantities[0].comparator, ">")
        self.assertEqual(quantities[0].canonical_unit, "ug/24h")

    def test_empty_refusal_and_out_of_scope_responses_produce_no_claims(self):
        """Verifies empty, refusal, clarification, and out-of-scope system messages yield zero clinical claims."""
        insufficient = (
            "The available clinical practice guidelines do not contain sufficient evidence "
            "to answer this specific question. Please consult a qualified gastroenterologist, "
            "hepatologist, or neurologist for individualized clinical guidance."
        )
        for msg in ("", "   ", NO_DOCS_MSG, OUT_OF_SCOPE_MSG, CLARIFICATION_MSG, insufficient):
            self.assertEqual(split_clinical_claims(msg), [], f"Expected no claims for: {msg!r}")

        self.assertTrue(is_boilerplate_or_footer("Source: AASLD WD Guidelines.pdf, p. 7"))
        self.assertTrue(is_boilerplate_or_footer("Evidence Gap: Not covered."))
        self.assertFalse(is_boilerplate_or_footer("Evidence Gap: Not covered.", include_evidence_gap=True))

    def test_markdown_atx_heading_without_colon_excluded(self):
        """Verifies standalone markdown ATX headings without a trailing colon (e.g. '### Dosing Protocol') are excluded."""
        self.assertTrue(is_boilerplate_or_footer("### Dosing Protocol"))
        self.assertTrue(is_boilerplate_or_footer("## Summary of Recommendations"))

        sample = (
            "### Dosing Protocol\n"
            "Start D-penicillamine at 0.25 mg/day vs. trientine 750-1,000 mg/day "
            "(e.g., in ATP7B 13q14.3 patients with urinary copper > 100 µg/24 h) [AASLD WD Guidelines.pdf, p. 12].\n"
            "Evidence Gap: Experimental therapy not established.\n"
            "References: AASLD WD Guidelines.pdf, p. 12"
            + CLINICAL_CDS_NOTE
        )
        claims = split_clinical_claims(sample)
        self.assertEqual(len(claims), 1)
        self.assertNotIn("Dosing Protocol", claims[0].claim_text)
        self.assertIn("Start D-penicillamine at 0.25 mg/day", claims[0].claim_text)
        self.assertEqual(claims[0].citations, (("AASLD WD Guidelines.pdf", 12),))
        self.assertEqual(
            [(q.numeric_values, q.canonical_unit, q.comparator, q.is_range) for q in claims[0].quantities],
            [
                ((0.25,), "mg/day", None, False),
                ((750.0, 1000.0), "mg/day", None, True),
                ((100.0,), "ug/24h", ">", False),
            ],
        )


if __name__ == "__main__":
    unittest.main()
