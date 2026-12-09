"""Tests for deterministic student-specific query routing and benchmark preservation."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from engine.dataset_manager import save_dataset_atomically
from engine.skillbridge_engine import SkillBridgeEngine
from tests.test_dataset_upload import _build_sample_csv_bytes


class TestStudentSpecificQueries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"GOOGLE_API_KEY": ""}, clear=False):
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
