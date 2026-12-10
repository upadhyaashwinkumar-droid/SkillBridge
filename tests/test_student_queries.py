"""Tests for deterministic student-specific query routing and benchmark preservation."""

import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from engine.dataset_manager import save_dataset_atomically
from engine.skillbridge_engine import SkillBridgeEngine
from engine.student_metrics import (
    ALERT_LABELS,
    calculate_student_metrics,
    classify_alert,
)
from tests.test_dataset_upload import _build_sample_csv_bytes


class TestStudentSpecificQueries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import streamlit as st

        with patch.dict(os.environ, {"GOOGLE_API_KEY": ""}, clear=False):
            with patch.object(st, "secrets", {}):
                cls.engine = SkillBridgeEngine()

    def test_benchmark_train_csv_preserved(self):
        train = pd.read_csv(Path(__file__).resolve().parent.parent / "Query Files" / "train.csv")
        for _, row in train.iterrows():
            res = self.engine.answer(row["query"])
            self.assertEqual(res["answerable"], row["answerable"], row["query_id"])
            self.assertAlmostEqual(res["lookup_value"], row["lookup_value"], places=2, msg=row["query_id"])
            self.assertAlmostEqual(res["rule_value"], row["rule_value"], places=2, msg=row["query_id"])
            self.assertAlmostEqual(res["final_answer"], row["final_answer"], places=2, msg=row["query_id"])

    def test_student_details_and_all_specific_questions(self):
        queries = [
            "Show me the details about STU009",
            "Show details about STU0009.",
            "What is STU009's attendance?",
            "What are STU009's grades?",
            "Which course is STU009 enrolled in?",
            "Who is STU009's mentor?",
            "What is STU009's alert status?",
        ]
        for query in queries:
            res = self.engine.answer(query)
            self.assertEqual(res["answerable"], 1, query)
            self.assertEqual(res["policy_evidence"], [], query)
            self.assertIsNotNone(res["display_answer"], query)
            self.assertEqual(len(res["records"]), 1, query)
            self.assertEqual(res["records"][0]["student_id"], "STU0009", query)

        # Verify specific fields in the returned answers
        self.assertIn("weighted attendance", self.engine.answer("What is STU009's attendance?")["display_answer"].lower())
        self.assertIn("overall grade", self.engine.answer("What are STU009's grades?")["display_answer"].lower())
        self.assertIn("enrolled in", self.engine.answer("Which course is STU009 enrolled in?")["display_answer"].lower())
        self.assertIn("mentored by", self.engine.answer("Who is STU009's mentor?")["display_answer"].lower())
        self.assertIn("alert status", self.engine.answer("What is STU009's alert status?")["display_answer"].lower())

    def test_invalid_student_id_returns_not_found(self):
        res = self.engine.answer("Show me the details about STU9999")
        self.assertEqual(res["answerable"], 1)
        self.assertEqual(res["records"], [])
        self.assertEqual(res["policy_evidence"], [])
        self.assertIn("not found", res["display_answer"].lower())
        self.assertIn("STU9999", res["display_answer"])

    def test_policy_question_still_routes_to_policy_engine(self):
        res = self.engine.answer("What is the minimum attendance policy for students?")
        self.assertEqual(res["answerable"], 0)
        self.assertIsNone(res["records"])

    def test_attendance_count_supports_global_dynamic_thresholds(self):
        for threshold in (60, 75, 82.5):
            with self.subTest(threshold=threshold):
                result = self.engine.answer(
                    f"How many students have weighted attendance below {threshold}%?"
                )
                expected = int((self.engine.stu["weighted_att"] < threshold).sum())
                self.assertEqual(result["answerable"], 1)
                self.assertEqual(result["final_answer"], float(expected))

        listed = self.engine.answer(
            "Show students with weighted attendance below 75%"
        )
        self.assertEqual(listed["answerable"], 1)
        self.assertTrue(listed["records"])
        self.assertTrue(
            all(record["weighted_attendance_pct"] < 75 for record in listed["records"])
        )

        exact_threshold = float(self.engine.stu["weighted_att"].iloc[0])
        exact_result = self.engine.answer(
            f"How many students have weighted attendance below {exact_threshold}%?"
        )
        self.assertEqual(
            exact_result["final_answer"],
            float((self.engine.stu["weighted_att"] < exact_threshold).sum()),
        )

    def test_student_lists_rankings_and_filters_return_actual_records(self):
        first_student = self.engine.stu.iloc[0]
        batch = first_student["batch"]
        course = first_student["course_name"]
        result = self.engine.answer(
            f"List students in {batch} enrolled in {course}"
        )
        expected = self.engine.stu.loc[
            self.engine.stu["batch"].eq(batch)
            & self.engine.stu["course_name"].eq(course)
        ].sort_index()
        self.assertEqual(
            [record["student_id"] for record in result["records"]],
            expected.index.tolist(),
        )

        ranked = self.engine.answer("Show the top 3 students by grade")
        expected_ranked = (
            self.engine.stu.reset_index()
            .sort_values(["grade", "student_id"], ascending=[False, True])
            .head(3)
        )
        self.assertEqual(
            [record["student_id"] for record in ranked["records"]],
            expected_ranked["student_id"].tolist(),
        )
        self.assertEqual(
            [record["grade"] for record in ranked["records"]],
            [round(float(grade), 2) for grade in expected_ranked["grade"]],
        )

        highest = self.engine.answer(f"Who is the highest-grade student in {course}?")
        expected_course = self.engine.stu[
            self.engine.stu["course_name"].eq(course)
        ]
        expected_highest_id = expected_course["grade"].idxmax()
        self.assertEqual(highest["records"][0]["student_id"], expected_highest_id)

    def test_student_comparison_and_empty_lists_return_grounded_results(self):
        student_ids = self.engine.stu.index[:2].tolist()
        comparison = self.engine.answer(
            f"Compare {student_ids[0]} and {student_ids[1]} by weighted attendance"
        )
        self.assertEqual(
            [record["student_id"] for record in comparison["records"]],
            student_ids,
        )
        self.assertEqual(
            [record["weighted_attendance_pct"] for record in comparison["records"]],
            self.engine.stu.loc[student_ids, "weighted_att"].round(2).tolist(),
        )

        empty = self.engine.answer(
            "Show students with weighted attendance below 0%"
        )
        self.assertEqual(empty["records"], [])
        self.assertIn("no students found", empty["display_answer"].lower())

    def test_counts_all_actual_alert_classifications(self):
        for code, label in ALERT_LABELS.items():
            with self.subTest(alert=label):
                result = self.engine.answer(
                    f"How many students have a {label} alert?"
                )
                expected = int((self.engine.stu["alert"] == code).sum())
                self.assertEqual(result["answerable"], 1)
                self.assertEqual(result["final_answer"], float(expected))

    def test_course_and_mentor_catalog_queries_return_csv_records(self):
        all_courses = self.engine.answer("List all courses")
        self.assertEqual(len(all_courses["records"]), len(self.engine.courses_df))
        self.assertEqual(
            all_courses["records"],
            self.engine.courses_df.to_dict(orient="records"),
        )

        course_id = self.engine.courses_df.iloc[0]["course_id"]
        course = self.engine.answer(f"Show details for course {course_id}")
        self.assertEqual(len(course["records"]), 1)
        self.assertEqual(course["records"][0]["course_id"], course_id)

        all_mentors = self.engine.answer("List all mentors")
        self.assertEqual(len(all_mentors["records"]), len(self.engine.mentors_df))
        self.assertEqual(
            all_mentors["records"],
            self.engine.mentors_df.to_dict(orient="records"),
        )

        mentor_id = self.engine.mentors_df.iloc[0]["mentor_id"]
        mentor = self.engine.answer(f"Show details about mentor {mentor_id}")
        self.assertEqual(len(mentor["records"]), 1)
        self.assertEqual(mentor["records"][0]["mentor_id"], mentor_id)

    def test_universal_records_cover_all_dataset_categories(self):
        student_id = str(self.engine.students_df.iloc[0]["student_id"])
        student_result = self.engine.answer(
            f"What is the weighted attendance for {student_id}?"
        )
        self.assertEqual(student_result["record_category"], "students")
        self.assertEqual(
            [record["student_id"] for record in student_result["records"]],
            [student_id],
        )

        course_id = str(self.engine.courses_df.iloc[0]["course_id"])
        course_result = self.engine.answer(f"Show details for course {course_id}")
        self.assertEqual(course_result["record_category"], "courses")
        self.assertEqual(course_result["records"][0]["course_id"], course_id)

        mentor_id = str(self.engine.mentors_df.iloc[0]["mentor_id"])
        mentor_result = self.engine.answer(f"Show details about mentor {mentor_id}")
        self.assertEqual(mentor_result["record_category"], "mentors")
        self.assertEqual(mentor_result["records"][0]["mentor_id"], mentor_id)

        for query, records in (
            ("How many courses are available?", self.engine.courses_df),
            ("How many mentors are there?", self.engine.mentors_df),
        ):
            with self.subTest(query=query):
                result = self.engine.answer(query)
                self.assertEqual(len(result["records"]), len(records))
                self.assertEqual(result["scalar_answer"], len(records))

        expected_assessments = self.engine.assessments_df[
            self.engine.assessments_df["student_id"].eq(student_id)
        ]
        assessment_result = self.engine.answer(
            f"Show assessment records for {student_id}"
        )
        self.assertEqual(assessment_result["record_category"], "assessments")
        self.assertEqual(
            assessment_result["records"],
            expected_assessments.to_dict(orient="records"),
        )

        expected_attendance = self.engine.attendance_df[
            self.engine.attendance_df["student_id"].eq(student_id)
        ]
        attendance_result = self.engine.answer(
            f"Show attendance records for {student_id}"
        )
        self.assertEqual(attendance_result["record_category"], "attendance")
        self.assertEqual(
            attendance_result["records"],
            expected_attendance.to_dict(orient="records"),
        )

        count_result = self.engine.answer(
            f"How many assessments has student {student_id} completed?"
        )
        self.assertEqual(count_result["scalar_answer"], len(expected_assessments))
        self.assertEqual(
            len(count_result["records"]),
            len(expected_assessments),
        )

    def test_grade_and_alert_filters_return_matching_student_rows(self):
        below_threshold = self.engine.answer("Show students with grade below 50")
        self.assertEqual(below_threshold["record_category"], "students")
        self.assertTrue(below_threshold["records"])
        self.assertTrue(
            all(record["grade"] < 50 for record in below_threshold["records"])
        )

        alert_code = next(
            code
            for code, _ in ALERT_LABELS.items()
            if (self.engine.stu["alert"] == code).any()
        )
        alert_name = ALERT_LABELS[alert_code]
        alert_result = self.engine.answer(
            f"List students with a {alert_name} alert"
        )
        self.assertEqual(alert_result["record_category"], "students")
        self.assertTrue(alert_result["records"])
        self.assertTrue(
            all(record["alert"] == alert_name for record in alert_result["records"])
        )

    def test_shared_metrics_match_engine_metrics(self):
        metrics = calculate_student_metrics(
            self.engine.students_df,
            self.engine.assessments_df,
            self.engine.attendance_df,
        )
        for metric in ("grade", "weighted_att", "simple_att", "alert"):
            pd.testing.assert_series_equal(
                metrics[metric],
                self.engine.stu[metric],
                check_names=False,
                check_dtype=False,
            )
        expected_alerts = {
            student_id: classify_alert(row["grade"], row["weighted_att"])
            for student_id, row in metrics.iterrows()
        }
        self.assertEqual(metrics["alert"].to_dict(), expected_alerts)

    def test_scenario_alert_queries_use_shared_classifier(self):
        student = next(
            row
            for _, row in self.engine.stu.iterrows()
            if classify_alert(row.grade, row.weighted_att)
            != classify_alert(row.grade, 80)
        )
        result = self.engine.answer(
            f"If {student.student_name}'s weighted attendance were exactly 80%, "
            "would their alert color change from current?"
        )
        self.assertEqual(result["answerable"], 1)
        self.assertEqual(result["final_answer"], 1.0)

        student = next(
            row
            for _, row in self.engine.stu.iterrows()
            if classify_alert(row.grade, row.weighted_att)
            != classify_alert(row.grade + 10, row.weighted_att)
        )
        result = self.engine.answer(
            f"Would the alert color change if {student.student_name}'s grade "
            "increased by 10 points?"
        )
        self.assertEqual(result["answerable"], 1)
        self.assertEqual(result["final_answer"], 1.0)

    def test_alert_thresholds_are_strict_at_boundaries(self):
        self.assertEqual(classify_alert(49.99, 80), 1)
        self.assertEqual(classify_alert(80, 59.99), 1)
        self.assertEqual(classify_alert(50, 60), 2)
        self.assertEqual(classify_alert(65, 69.99), 2)
        self.assertEqual(classify_alert(65, 70), 3)
        self.assertEqual(classify_alert(75, 75), 4)

        student_specs = [
            ("RED_GRADE", 49.99, 80, 1),
            ("RED_ATTENDANCE", 80, 59, 1),
            ("RED_BOUNDARY", 50, 60, 2),
            ("YELLOW_BOUNDARY", 65, 69, 2),
            ("ORANGE_BOUNDARY", 65, 70, 3),
            ("GREEN_BOUNDARY", 75, 75, 4),
        ]
        students = pd.DataFrame({"student_id": [spec[0] for spec in student_specs]})
        assessments = pd.DataFrame(
            [
                {
                    "student_id": student_id,
                    "type": component,
                    "scored": grade,
                    "max_score": 100,
                }
                for student_id, grade, _, _ in student_specs
                for component in ("quiz", "assignment", "project", "exam")
            ]
        )
        attendance = pd.DataFrame(
            [
                {
                    "student_id": student_id,
                    "date": (
                        pd.Timestamp("2025-01-01") + pd.Timedelta(days=day - 1)
                    ).strftime("%Y-%m-%d"),
                    "session_type": "lecture",
                    "status": "present" if day <= attendance_pct else "absent",
                }
                for student_id, _, attendance_pct, _ in student_specs
                for day in range(1, 101)
            ]
        )
        metrics = calculate_student_metrics(students, assessments, attendance)
        expected = {student_id: alert for student_id, _, _, alert in student_specs}
        self.assertEqual(metrics["alert"].to_dict(), expected)

    def test_google_api_key_environment_precedes_streamlit_secrets(self):
        from engine.skillbridge_engine import _get_google_api_key
        import streamlit as st

        with patch.object(st, "secrets", {"GOOGLE_API_KEY": "secrets-test-key"}):
            with patch.dict(os.environ, {"GOOGLE_API_KEY": "environment-test-key"}):
                self.assertEqual(_get_google_api_key(), "environment-test-key")
            with patch.dict(os.environ, {"GOOGLE_API_KEY": ""}):
                self.assertEqual(_get_google_api_key(), "secrets-test-key")

    def test_mocked_gemini_embeddings_and_faiss_policy_retrieval(self):
        class FakeModels:
            @staticmethod
            def embed_content(model, contents, config):
                vectors = []
                for text in contents:
                    digest = hashlib.sha256(text.encode("utf-8")).digest()[:8]
                    vectors.append([float(value + 1) for value in digest])
                return SimpleNamespace(
                    embeddings=[
                        SimpleNamespace(values=vector) for vector in vectors
                    ]
                )

            @staticmethod
            def generate_content(model, contents, config):
                return SimpleNamespace(text="Mock policy answer.")

        fake_client = SimpleNamespace(models=FakeModels())
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-only-key"}):
            with patch(
                "engine.skillbridge_engine.genai.Client", return_value=fake_client
            ) as client_factory:
                engine = SkillBridgeEngine()

        client_factory.assert_called_once_with(api_key="test-only-key")
        result = engine.answer("What does the attendance policy say?")
        self.assertTrue(result["policy_search_available"])
        self.assertTrue(result["policy_evidence"])
        self.assertIn("Mock policy answer.", result["display_answer"])

    def test_uploaded_dataset_with_custom_id_format(self):
        sample = _build_sample_csv_bytes()
        # Rename STU0001/STU0002 to STD01/STD02 to verify dynamic ID format detection
        for fname in ("students.csv", "assessments.csv", "attendance.csv"):
            text = sample[fname].decode("utf-8").replace("STU0001", "STD01").replace("STU0002", "STD02")
            sample[fname] = text.encode("utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "custom"
            save_dataset_atomically(sample, target_dir=data_dir, source_label="custom")
            with patch.dict(os.environ, {"GOOGLE_API_KEY": ""}, clear=False):
                import streamlit as st

                with patch.object(st, "secrets", {}):
                    eng = SkillBridgeEngine(data_dir=data_dir)
                res = eng.answer("Show details about STD02")
                self.assertEqual(res["answerable"], 1)
                self.assertEqual(res["records"][0]["student_id"], "STD02")
                missing = eng.answer("Show details about STD99")
                self.assertEqual(missing["answerable"], 1)
                self.assertEqual(missing["records"], [])
                self.assertIn("not found", missing["display_answer"].lower())


if __name__ == "__main__":
    unittest.main()
