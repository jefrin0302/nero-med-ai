"""
tests/test_phase4_fhir.py

Comprehensive Unit & Endpoint Test Suite for Phase 4 Step 4.1 (FHIR / UCUM / CDS Hooks):
1. UCUM unit conversions (SI <-> US conventional) and UnsupportedUnitError handling.
2. Full FHIR R4 Bundle ingestion (SI and US units, missing resources -> UNASSESSED,
   active D-penicillamine MedicationStatement -> treatment monitoring mode, specimen notes).
3. Outbound FHIR R4 `RiskAssessment` and `DetectedIssue` bundle generation.
4. SMART on FHIR (`/.well-known/smart-configuration`) and CDS Hooks 2.0 (`GET /cds-services`,
   `POST /cds-services/neuromed-patient-view`, `POST /cds-services/neuromed-order-select`)
   including alert-fatigue suppression (`cards == []` on healthy patient) and CSRF exemption.
"""

import unittest

from app import app
from clinical_safety import evaluate_clinical_safety
from clinical_schema import (
    ACMGVariantTier,
    ClinicalStatus,
    TreatmentRegimen,
    evaluate_leipzig_score,
)
from fhir_integration import (
    UnsupportedUnitError,
    build_fhir_risk_assessment,
    convert_to_canonical_unit,
    fhir_bundle_to_patient_schema,
)


class TestPhase4FHIRInteroperability(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_ucum_conversions_and_unknown_unit_errors(self):
        val_cp, u_cp = convert_to_canonical_unit("ceruloplasmin_level", 0.08, "g/L")
        self.assertAlmostEqual(val_cp, 8.0, places=2)
        self.assertEqual(u_cp, "mg/dL")

        val_ucu, u_ucu = convert_to_canonical_unit("copper_urine", 2.5, "umol/24h")
        self.assertAlmostEqual(val_ucu, 158.87, places=2)
        self.assertEqual(u_ucu, "ug/24h")

        val_hcu, u_hcu = convert_to_canonical_unit("hepatic_copper_quantitative", 4.5, "umol/g")
        self.assertAlmostEqual(val_hcu, 285.96, places=2)
        self.assertEqual(u_hcu, "ug/g")

        val_tb, u_tb = convert_to_canonical_unit("total_bilirubin", 171.04, "umol/L")
        self.assertAlmostEqual(val_tb, 10.0, places=2)
        self.assertEqual(u_tb, "mg/dL")

        val_alb, u_alb = convert_to_canonical_unit("albumin", 35.0, "g/L")
        self.assertAlmostEqual(val_alb, 3.5, places=2)
        self.assertEqual(u_alb, "g/dL")

        with self.assertRaises(UnsupportedUnitError):
            convert_to_canonical_unit("ceruloplasmin_level", 1.0, "mmol/L")

        with self.assertRaises(UnsupportedUnitError):
            convert_to_canonical_unit("total_bilirubin", 5.0, "bogus_unit")

    def test_fhir_r4_bundle_ingestion_si_and_us_with_unassessed_preservation(self):
        si_bundle = {
            "resourceType": "Bundle",
            "type": "collection",
            "entry": [
                {
                    "resource": {
                        "resourceType": "Patient",
                        "id": "fhir-pat-001",
                        "name": [{"text": "Clara Vance"}],
                        "gender": "female",
                        "birthDate": "2002-05-10",
                    }
                },
                {
                    "resource": {
                        "resourceType": "Observation",
                        "status": "final",
                        "code": {"coding": [{"system": "http://loinc.org", "code": "2064-4"}]},
                        "valueQuantity": {"value": 0.08, "unit": "g/L", "code": "g/L"},
                    }
                },
                {
                    "resource": {
                        "resourceType": "Observation",
                        "status": "final",
                        "code": {"coding": [{"system": "http://loinc.org", "code": "5633-3"}]},
                        "valueQuantity": {"value": 2.5, "unit": "umol/24h", "code": "umol/24h"},
                    }
                },
                {
                    "resource": {
                        "resourceType": "Observation",
                        "status": "final",
                        "code": {"coding": [{"system": "http://loinc.org", "code": "17865-7"}]},
                        "valueQuantity": {"value": 4.5, "unit": "umol/g", "code": "umol/g"},
                    }
                },
                {
                    "resource": {
                        "resourceType": "Observation",
                        "status": "final",
                        "code": {"coding": [{"system": "http://loinc.org", "code": "1975-2"}]},
                        "valueQuantity": {"value": 171.04, "unit": "umol/L", "code": "umol/L"},
                        "note": [{"text": "Specimen hemolyzed during draw"}],
                    }
                },
                {
                    "resource": {
                        "resourceType": "Observation",
                        "status": "final",
                        "code": {"coding": [{"system": "http://loinc.org", "code": "48018-6", "display": "ATP7B variant"}]},
                        "component": [
                            {"valueCodeableConcept": {"coding": [{"code": "LA6668-3", "display": "Pathogenic"}]}},
                            {"valueCodeableConcept": {"coding": [{"code": "LA26332-9", "display": "Likely pathogenic"}], "text": "in_trans"}},
                        ],
                    }
                },
                {
                    "resource": {
                        "resourceType": "MedicationStatement",
                        "status": "active",
                        "medicationCodeableConcept": {
                            "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "7980", "display": "Penicillamine"}]
                        },
                    }
                },
            ],
        }

        patient, meta = fhir_bundle_to_patient_schema(si_bundle)
        self.assertEqual(meta["patient_id"], "fhir-pat-001")
        self.assertEqual(meta["patient_name"], "Clara Vance")
        self.assertEqual(patient.sex.value, "Female")
        self.assertAlmostEqual(patient.ceruloplasmin_level.value, 8.0, places=2)
        self.assertAlmostEqual(patient.copper_urine.value, 158.87, places=2)
        self.assertAlmostEqual(patient.hepatic_copper_quantitative.value, 285.96, places=2)
        self.assertAlmostEqual(patient.total_bilirubin.value, 10.0, places=2)
        self.assertEqual(patient.atp7b_genetics.allele_1_tier, ACMGVariantTier.PATHOGENIC)
        self.assertEqual(patient.atp7b_genetics.allele_2_tier, ACMGVariantTier.LIKELY_PATHOGENIC)
        self.assertEqual(patient.treatment_monitoring.regimen, TreatmentRegimen.D_PENICILLAMINE)
        self.assertEqual(patient.specimen_quality.hemolyzed_sample.status, ClinicalStatus.PRESENT)

        # Missing resources strictly stay UNASSESSED
        self.assertEqual(patient.kayser_fleischer_rings.status, ClinicalStatus.UNASSESSED)
        self.assertEqual(patient.coombs_negative_hemolytic_anemia.status, ClinicalStatus.UNASSESSED)
        self.assertEqual(patient.neuropsychiatric_or_mri.status, ClinicalStatus.UNASSESSED)

        leipzig = evaluate_leipzig_score(patient)
        # +2 cerulo +2 urine +2 hepatic +4 ATP7B = 10
        self.assertEqual(leipzig.confirmed_leipzig_score, 10)
        self.assertEqual(
            set(leipzig.unassessed_domains),
            {"kayser_fleischer_rings", "neuropsychiatric_or_mri", "coombs_negative_hemolytic_anemia"},
        )

        # Outbound RiskAssessment + DetectedIssue generation
        safety = evaluate_clinical_safety(patient, leipzig_result=leipzig, ml_probability=0.92)
        outbound = build_fhir_risk_assessment(
            patient_id="fhir-pat-001",
            patient_schema=patient,
            leipzig_result=leipzig,
            safety_result=safety,
            ml_probability=0.92,
        )
        self.assertEqual(outbound["resourceType"], "Bundle")
        self.assertEqual(outbound["risk_assessment"]["resourceType"], "RiskAssessment")
        self.assertEqual(outbound["risk_assessment"]["status"], "final")
        self.assertEqual(outbound["risk_assessment"]["prediction"][0]["probabilityDecimal"], 0.92)
        self.assertGreaterEqual(len(outbound["detected_issues"]), 1)
        self.assertTrue(all(d["resourceType"] == "DetectedIssue" for d in outbound["detected_issues"]))

        # Also test US conventional unit bundle
        us_bundle = {
            "resourceType": "Bundle",
            "entry": [
                {
                    "resource": {
                        "resourceType": "Observation",
                        "status": "final",
                        "code": {"coding": [{"system": "http://loinc.org", "code": "2064-4"}]},
                        "valueQuantity": {"value": 15.0, "unit": "mg/dL", "code": "mg/dL"},
                    }
                }
            ],
        }
        p_us, _ = fhir_bundle_to_patient_schema(us_bundle)
        self.assertAlmostEqual(p_us.ceruloplasmin_level.value, 15.0, places=2)

    def test_smart_configuration_and_cds_hooks_patient_view(self):
        # 1. SMART configuration
        smart_resp = self.client.get("/.well-known/smart-configuration")
        self.assertEqual(smart_resp.status_code, 200)
        smart_json = smart_resp.get_json()
        self.assertIn("authorization_endpoint", smart_json)
        self.assertIn("patient/Observation.read", smart_json["scopes_supported"])

        # 2. CDS Hooks Discovery
        disc_resp = self.client.get("/cds-services")
        self.assertEqual(disc_resp.status_code, 200)
        services = {s["id"]: s for s in disc_resp.get_json()["services"]}
        self.assertIn("neuromed-patient-view", services)
        self.assertIn("neuromed-order-select", services)

        # 3. patient-view on ALF / NWI >= 11 -> critical card
        alf_payload = {
            "hook": "patient-view",
            "hookInstance": "inst-alf-1",
            "context": {"patientId": "pat-alf-1"},
            "prefetch": {
                "observations": {
                    "resourceType": "Bundle",
                    "entry": [
                        {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "1975-2"}]}, "valueQuantity": {"value": 14.0, "code": "mg/dL"}}},
                        {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "6301-6"}]}, "valueQuantity": {"value": 2.3, "code": "ratio"}}},
                        {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "1920-8"}]}, "valueQuantity": {"value": 250.0, "code": "U/L"}}},
                        {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "6690-2"}]}, "valueQuantity": {"value": 12.0, "code": "10*9/L"}}},
                        {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "1751-7"}]}, "valueQuantity": {"value": 2.2, "code": "g/dL"}}},
                    ],
                },
                "conditions": {
                    "resourceType": "Bundle",
                    "entry": [
                        {"resource": {"resourceType": "Condition", "code": {"coding": [{"code": "13920009", "display": "Hepatic encephalopathy"}]}}}
                    ],
                },
            },
        }
        res_alf = self.client.post("/cds-services/neuromed-patient-view", json=alf_payload)
        self.assertEqual(res_alf.status_code, 200)
        cards_alf = res_alf.get_json()["cards"]
        self.assertGreaterEqual(len(cards_alf), 1)
        self.assertEqual(cards_alf[0]["indicator"], "critical")
        self.assertEqual(cards_alf[0]["links"][0]["type"], "smart")

        # 4. patient-view on healthy patient -> empty cards [] (no alert fatigue)
        healthy_payload = {
            "hook": "patient-view",
            "hookInstance": "inst-healthy-1",
            "context": {"patientId": "pat-healthy-1"},
            "prefetch": {
                "observations": {
                    "resourceType": "Bundle",
                    "entry": [
                        {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "2064-4"}]}, "valueQuantity": {"value": 28.0, "code": "mg/dL"}}},
                        {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "5633-3"}]}, "valueQuantity": {"value": 22.0, "code": "ug/24h"}}},
                        {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "1742-6"}]}, "valueQuantity": {"value": 24.0, "code": "U/L"}}},
                        {"resource": {"resourceType": "Observation", "status": "final", "code": {"coding": [{"code": "1920-8"}]}, "valueQuantity": {"value": 22.0, "code": "U/L"}}},
                    ],
                }
            },
        }
        res_healthy = self.client.post("/cds-services/neuromed-patient-view", json=healthy_payload)
        self.assertEqual(res_healthy.status_code, 200)
        self.assertEqual(res_healthy.get_json()["cards"], [])

    def test_cds_hooks_order_select_paradoxical_worsening_and_csrf_exemption(self):
        # Verify CSRF exemption works even when TESTING=False
        orig_testing = app.config.get("TESTING", False)
        app.config["TESTING"] = False
        app.config["WTF_CSRF_ENABLED"] = True
        try:
            order_payload = {
                "hook": "order-select",
                "hookInstance": "inst-order-1",
                "context": {
                    "patientId": "pat-neuro-1",
                    "draftOrders": {
                        "resourceType": "Bundle",
                        "entry": [
                            {
                                "resource": {
                                    "resourceType": "MedicationRequest",
                                    "status": "draft",
                                    "intent": "order",
                                    "medicationCodeableConcept": {
                                        "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "7980", "display": "D-penicillamine"}]
                                    },
                                }
                            }
                        ],
                    },
                },
                "prefetch": {
                    "conditions": {
                        "resourceType": "Bundle",
                        "entry": [
                            {
                                "resource": {
                                    "resourceType": "Condition",
                                    "code": {"coding": [{"system": "http://snomed.info/sct", "code": "15802004", "display": "Dystonia"}]},
                                    "severity": {"coding": [{"system": "http://snomed.info/sct", "code": "24484000", "display": "Severe"}]},
                                }
                            }
                        ],
                    }
                },
            }
            res = self.client.post("/cds-services/neuromed-order-select", json=order_payload)
            self.assertEqual(res.status_code, 200)
            cards = res.get_json()["cards"]
            self.assertEqual(len(cards), 1)
            self.assertEqual(cards[0]["indicator"], "critical")
            self.assertIn("Paradoxical Neurological Worsening", cards[0]["summary"])

            # Non-WD medication order yields empty cards []
            benign_order = {
                "hook": "order-select",
                "context": {
                    "patientId": "pat-neuro-1",
                    "draftOrders": {
                        "resourceType": "Bundle",
                        "entry": [
                            {
                                "resource": {
                                    "resourceType": "MedicationRequest",
                                    "status": "draft",
                                    "intent": "order",
                                    "medicationCodeableConcept": {"text": "Acetaminophen 500 mg"},
                                }
                            }
                        ],
                    },
                },
            }
            res_ok = self.client.post("/cds-services/neuromed-order-select", json=benign_order)
            self.assertEqual(res_ok.status_code, 200)
            self.assertEqual(res_ok.get_json()["cards"], [])
        finally:
            app.config["TESTING"] = orig_testing


if __name__ == "__main__":
    unittest.main()
