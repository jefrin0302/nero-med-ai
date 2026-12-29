"""
tests/test_longitudinal_comparison.py

Automated test suite for Longitudinal Patient Report Storage & Comparison Feature:
1. Multi-visit report linking by patient_id without overwriting historical records.
2. Schema migration verification for test_date, test_type, and parameters_json.
3. Accurate delta calculations: absolute change and percentage change.
4. Correct clinical trend badges (improving, worsening, stable) based on reference boundaries.
5. Multi-visit matrix generation across Day 1, Day 15, Day 20, etc.
6. Backward compatibility for single-visit patients.
7. Flask web view and API endpoint integration.
"""

import unittest
import os
import tempfile
import shutil
import json
from datetime import datetime, timedelta

from app import app
from database import (
    init_db,
    create_or_update_patient,
    save_assessment,
    get_patient_by_id,
    get_patient_history,
    create_lab_report,
    get_lab_reports,
    get_patient_longitudinal_series,
    build_parameters_dict,
    BIOMARKER_SPECS,
    open_db
)


class TestLongitudinalReportComparison(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.test_db = os.path.join(self.temp_dir, "test_longitudinal.db")
        init_db(self.test_db)
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        app.config["DB_PATH"] = self.test_db
        self.client = app.test_client()

        from database import create_user
        import time
        self.user = create_user("test_clinician", "ClinicianPass123!", "Dr. Test Clinician", "clinician", db_path=self.test_db)
        with self.client.session_transaction() as sess:
            sess["user_id"] = self.user["user_id"]
            sess["username"] = self.user["username"]
            sess["role"] = self.user["role"]
            sess["full_name"] = self.user["full_name"]
            sess["last_active"] = time.time()

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _sample_inputs(self, **overrides):
        base = {
            "Age": 30.0,
            "Sex": "Female",
            "Ceruloplasmin Level": 12.0,
            "Copper in Blood Serum": 140.0,
            "Free Copper in Blood Serum": 18.0,
            "Copper in Urine": 150.0,
            "ALT": 85.0,
            "AST": 75.0,
            "Total Bilirubin": 2.4,
            "Albumin": 3.4,
            "Alkaline Phosphatase (ALP)": 160.0,
            "Prothrombin Time / INR": 1.3,
            "Gamma-Glutamyl Transferase (GGT)": 65.0,
            "Kayser-Fleischer Rings": 1,
            "Neurological Symptoms Score": 3.0,
            "Psychiatric Symptoms": 1,
            "Cognitive Function Score": 75.0,
            "Family History": 1,
            "ATB7B Gene Mutation": 1,
            "Region": "North",
            "Socioeconomic Status": "High",
            "Alcohol Use": "False",
            "BMI": 22.0
        }
        base.update(overrides)
        return base

    def test_schema_includes_longitudinal_columns(self):
        """Verifies that assessments and lab_reports tables contain test_date, test_type, and parameters_json."""
        with open_db(self.test_db) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(assessments);")
            cols_assessments = [row[1] for row in cursor.fetchall()]
            self.assertIn("test_date", cols_assessments)
            self.assertIn("test_type", cols_assessments)
            self.assertIn("parameters_json", cols_assessments)

            cursor.execute("PRAGMA table_info(lab_reports);")
            cols_lab = [row[1] for row in cursor.fetchall()]
            self.assertIn("test_date", cols_lab)
            self.assertIn("test_type", cols_lab)
            self.assertIn("parameters_json", cols_lab)

    def test_multi_visit_linking_and_preservation(self):
        """Verifies that follow-up tests with the same patient_id create separate, timestamped records without overwriting."""
        patient = create_or_update_patient({
            "patient_id": "NEUROMED001",
            "patient_name": "Eleanor Rigby",
            "Age": 30.0,
            "Sex": "Female"
        }, db_path=self.test_db)
        pid = patient["patient_id"]

        # Day 1: Baseline Test
        inputs_day1 = self._sample_inputs()
        id1 = save_assessment(
            patient_id=pid,
            clinical_inputs=inputs_day1,
            prediction_results={
                "prediction_text": "High Predicted Risk",
                "prediction_label": 1,
                "probability": 0.95,
                "test_date": "2026-10-01 09:00:00"
            },
            db_path=self.test_db
        )

        # Day 15: Follow-up Test 1
        inputs_day15 = self._sample_inputs(
            **{"Copper in Urine": 95.0, "Ceruloplasmin Level": 16.5, "ALT": 50.0}
        )
        id2 = save_assessment(
            patient_id=pid,
            clinical_inputs=inputs_day15,
            prediction_results={
                "prediction_text": "High Predicted Risk",
                "prediction_label": 1,
                "probability": 0.75,
                "test_date": "2026-10-15 10:30:00"
            },
            db_path=self.test_db
        )

        # Day 20: Follow-up Test 2
        inputs_day20 = self._sample_inputs(
            **{"Copper in Urine": 55.0, "Ceruloplasmin Level": 21.0, "ALT": 35.0}
        )
        id3 = save_assessment(
            patient_id=pid,
            clinical_inputs=inputs_day20,
            prediction_results={
                "prediction_text": "Low Predicted Risk",
                "prediction_label": 0,
                "probability": 0.25,
                "test_date": "2026-10-20 14:15:00"
            },
            db_path=self.test_db
        )

        # Confirm all 3 separate records exist in history
        history = get_patient_history(pid, db_path=self.test_db)
        self.assertEqual(len(history), 3)
        self.assertEqual({h["assessment_id"] for h in history}, {id1, id2, id3})

        # Confirm Day 1 record was NOT overwritten by Day 20 values
        day1_rec = next(h for h in history if h["assessment_id"] == id1)
        self.assertEqual(day1_rec["copper_urine"], 150.0)
        self.assertEqual(day1_rec["ceruloplasmin_level"], 12.0)

    def test_longitudinal_series_deltas_and_badges(self):
        """Verifies longitudinal series delta calculation, percentage changes, and clinical trend badges."""
        patient = create_or_update_patient({
            "patient_id": "NEUROMED002",
            "patient_name": "Arthur Pendelton"
        }, db_path=self.test_db)
        pid = patient["patient_id"]

        # Day 1: Baseline
        save_assessment(
            patient_id=pid,
            clinical_inputs=self._sample_inputs(**{"Copper in Urine": 100.0, "Ceruloplasmin Level": 10.0}),
            prediction_results={"probability": 0.9, "test_date": "2026-10-01 08:00:00"},
            db_path=self.test_db
        )

        # Day 15: Follow-up (Urine copper drops to 80, ceruloplasmin rises to 15)
        save_assessment(
            patient_id=pid,
            clinical_inputs=self._sample_inputs(**{"Copper in Urine": 80.0, "Ceruloplasmin Level": 15.0}),
            prediction_results={"probability": 0.6, "test_date": "2026-10-15 08:00:00"},
            db_path=self.test_db
        )

        series = get_patient_longitudinal_series(pid, comparison_type="assessment", db_path=self.test_db)
        self.assertEqual(series["total_visits"], 2)
        self.assertTrue(series["has_multiple_visits"])

        # Check visit timeline labels
        visits = series["visits"]
        self.assertEqual(visits[0]["day_label"], "Day 1")
        self.assertEqual(visits[0]["visit_day_label"], "Visit 1 (Day 1)")
        self.assertEqual(visits[1]["day_label"], "Day 15")
        self.assertEqual(visits[1]["visit_day_label"], "Visit 2 (Day 15)")

        # Check parameter row for Copper in Urine (lower is better: 80 - 100 = -20.0, pct = -20.0%)
        u_copper_row = next(p for p in series["parameters"] if "Urine" in p["label"])
        self.assertEqual(u_copper_row["latest_delta"], -20.0)
        self.assertEqual(u_copper_row["latest_pct"], -20.0)
        self.assertEqual(u_copper_row["trend_status"], "improved")
        self.assertEqual(u_copper_row["trend_badge"], "badge-improved")

        # Check parameter row for Ceruloplasmin (higher toward normal is better: 15 - 10 = +5.0, pct = +50.0%)
        cerulo_row = next(p for p in series["parameters"] if "Ceruloplasmin" in p["label"])
        self.assertEqual(cerulo_row["latest_delta"], 5.0)
        self.assertEqual(cerulo_row["latest_pct"], 50.0)
        self.assertEqual(cerulo_row["trend_status"], "improved")
        self.assertEqual(cerulo_row["trend_badge"], "badge-improved")

    def test_single_visit_backward_compatibility(self):
        """Verifies that a patient with only 1 assessment renders cleanly with baseline metadata without errors."""
        patient = create_or_update_patient({
            "patient_id": "NEUROMED003",
            "patient_name": "Single Visit Patient"
        }, db_path=self.test_db)
        pid = patient["patient_id"]

        save_assessment(
            patient_id=pid,
            clinical_inputs=self._sample_inputs(),
            prediction_results={"probability": 0.85, "test_date": "2026-10-01 09:00:00"},
            db_path=self.test_db
        )

        series = get_patient_longitudinal_series(pid, comparison_type="assessment", db_path=self.test_db)
        self.assertEqual(series["total_visits"], 1)
        self.assertFalse(series["has_multiple_visits"])
        self.assertEqual(series["visits"][0]["day_label"], "Day 1")

        # Web view for single-visit patient renders 200 OK
        res = self.client.get(f"/patient/{pid}/history")
        self.assertEqual(res.status_code, 200)
        self.assertIn("Baseline Test (Day 1) Recorded", res.get_data(as_text=True))

    def test_three_visit_comparison_table_and_api(self):
        """Verifies 3-visit longitudinal table rendering across Day 1, Day 15, Day 20 and API endpoint."""
        patient = create_or_update_patient({
            "patient_id": "NEUROMED004",
            "patient_name": "Longitudinal Star"
        }, db_path=self.test_db)
        pid = patient["patient_id"]

        for day, urine_cu, date_str in [(1, 140.0, "2026-10-01 09:00:00"), (15, 90.0, "2026-10-15 09:00:00"), (20, 42.0, "2026-10-20 09:00:00")]:
            save_assessment(
                patient_id=pid,
                clinical_inputs=self._sample_inputs(**{"Copper in Urine": urine_cu}),
                prediction_results={"probability": 0.9 - (day * 0.03), "test_date": date_str},
                db_path=self.test_db
            )

        # Test API endpoint
        res = self.client.get(f"/api/patient/{pid}/longitudinal")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["longitudinal"]["total_visits"], 3)
        self.assertEqual(data["longitudinal"]["visits"][0]["day_label"], "Day 1")
        self.assertEqual(data["longitudinal"]["visits"][0]["visit_day_label"], "Visit 1 (Day 1)")
        self.assertEqual(data["longitudinal"]["visits"][1]["day_label"], "Day 15")
        self.assertEqual(data["longitudinal"]["visits"][1]["visit_day_label"], "Visit 2 (Day 15)")
        self.assertEqual(data["longitudinal"]["visits"][2]["day_label"], "Day 20")
        self.assertEqual(data["longitudinal"]["visits"][2]["visit_day_label"], "Visit 3 (Day 20)")

        # Test Compare View
        res_compare = self.client.get(f"/patient/{pid}/compare")
        self.assertEqual(res_compare.status_code, 200)
        content = res_compare.get_data(as_text=True)
        self.assertIn("Full Multi-Visit Longitudinal Trajectory", content)
        self.assertIn("Day 1", content)
        self.assertIn("Day 15", content)
        self.assertIn("Day 20", content)

    def test_mocked_past_dates_day_offsets_and_labels(self):
        """Verifies visit number and relative day offset (Visit 1 (Day 1) / Visit 2 (Day 15)) with mocked past dates."""
        patient = create_or_update_patient({
            "patient_id": "NEUROMED005",
            "patient_name": "Mock Date Patient"
        }, db_path=self.test_db)
        pid = patient["patient_id"]

        now = datetime.now()
        # Mocked dates: 19 days ago (Day 1), 5 days ago (Day 15), today (Day 20)
        date_visit1 = (now - timedelta(days=19)).strftime("%Y-%m-%d %H:%M:%S")
        date_visit2 = (now - timedelta(days=5)).strftime("%Y-%m-%d %H:%M:%S")
        date_visit3 = now.strftime("%Y-%m-%d %H:%M:%S")

        save_assessment(pid, self._sample_inputs(), {"probability": 0.88, "test_date": date_visit1}, db_path=self.test_db)
        save_assessment(pid, self._sample_inputs(), {"probability": 0.50, "test_date": date_visit2}, db_path=self.test_db)
        save_assessment(pid, self._sample_inputs(), {"probability": 0.20, "test_date": date_visit3}, db_path=self.test_db)

        series = get_patient_longitudinal_series(pid, comparison_type="assessment", db_path=self.test_db)
        self.assertEqual(len(series["visits"]), 3)
        self.assertEqual(series["visits"][0]["visit_day_label"], "Visit 1 (Day 1)")
        self.assertEqual(series["visits"][0]["day_label"], "Day 1")
        self.assertEqual(series["visits"][1]["visit_day_label"], "Visit 2 (Day 15)")
        self.assertEqual(series["visits"][1]["day_label"], "Day 15")
        self.assertEqual(series["visits"][2]["visit_day_label"], "Visit 3 (Day 20)")
        self.assertEqual(series["visits"][2]["day_label"], "Day 20")

    def test_legacy_record_migration_and_backfill(self):
        """Verifies that init_db backfills test_date and parameters_json for legacy rows."""
        patient = create_or_update_patient({
            "patient_id": "NEUROMED006",
            "patient_name": "Legacy Row Patient"
        }, db_path=self.test_db)
        pid = patient["patient_id"]

        with open_db(self.test_db) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO assessments (
                    patient_id, ceruloplasmin_level, copper_urine, alt, ast,
                    prediction_text, probability, leipzig_score, test_date, parameters_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL);
            """, (pid, 11.5, 135.0, 72.0, 68.0, "High Risk", 0.91, 3))
            legacy_aid = cursor.lastrowid
            conn.commit()

        # Run init_db to trigger migration & backfill
        init_db(self.test_db)

        with open_db(self.test_db) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT test_date, test_type, parameters_json FROM assessments WHERE assessment_id = ?;", (legacy_aid,))
            row = cursor.fetchone()
            self.assertIsNotNone(row["test_date"])
            self.assertEqual(row["test_type"], "Clinical Diagnostic Assessment")
            self.assertIsNotNone(row["parameters_json"])
            params = json.loads(row["parameters_json"])
            self.assertIn("ceruloplasmin_level", params)
            self.assertEqual(params["ceruloplasmin_level"]["value"], 11.5)
            self.assertEqual(params["copper_urine"]["value"], 135.0)

        # Confirm longitudinal series includes backfilled legacy report seamlessly
        series = get_patient_longitudinal_series(pid, comparison_type="assessment", db_path=self.test_db)
        self.assertEqual(series["total_visits"], 1)
        self.assertEqual(series["visits"][0]["visit_day_label"], "Visit 1 (Day 1)")

    def test_responsive_and_print_table_styling(self):
        """Verifies horizontal scroll wrapper, sticky parameter column, and print CSS in rendered views."""
        patient = create_or_update_patient({
            "patient_id": "NEUROMED007",
            "patient_name": "Print & Responsive Patient"
        }, db_path=self.test_db)
        pid = patient["patient_id"]

        aid = save_assessment(
            pid,
            self._sample_inputs(),
            {"prediction_text": "High Risk", "probability": 0.89, "test_date": "2026-10-01 09:00:00"},
            db_path=self.test_db
        )
        save_assessment(
            pid,
            self._sample_inputs(**{"Copper in Urine": 80.0}),
            {"prediction_text": "High Risk", "probability": 0.65, "test_date": "2026-10-15 09:00:00"},
            db_path=self.test_db
        )
        save_assessment(
            pid,
            self._sample_inputs(**{"Copper in Urine": 45.0}),
            {"prediction_text": "Low Risk", "probability": 0.25, "test_date": "2026-10-20 09:00:00"},
            db_path=self.test_db
        )

        res_report = self.client.get(f"/assessment/{aid}/report")
        self.assertEqual(res_report.status_code, 200)
        html_report = res_report.get_data(as_text=True)
        self.assertIn("longitudinal-table-wrapper", html_report)
        self.assertIn("position: sticky", html_report)
        self.assertIn("@media print", html_report)

        res_compare = self.client.get(f"/patient/{pid}/compare")
        self.assertEqual(res_compare.status_code, 200)
        html_compare = res_compare.get_data(as_text=True)
        self.assertIn("matrix-table-wrapper", html_compare)
        self.assertIn("position: sticky", html_compare)


if __name__ == "__main__":
    unittest.main()
