"""Tests for Dataset Manager validation, persistent replacement, engine reload, and UI."""

import io
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import pandas as pd
from streamlit.testing.v1 import AppTest

from engine.dataset_manager import (
    REQUIRED_DATASET_FILES,
    extract_uploaded_csvs_from_files,
    extract_uploaded_csvs_from_zip,
    get_dataset_metadata,
    save_dataset_atomically,
    validate_dataset_bundle,
)
from engine.skillbridge_engine import SkillBridgeEngine


def _build_sample_csv_bytes() -> dict[str, bytes]:
    """Create a minimal, valid 5-file SkillBridge dataset in memory."""
    courses = pd.DataFrame(
        [
            {
                "course_id": "CRS001",
                "course_name": "Python Foundations",
                "total_modules": 10,
                "total_sessions": 20,
                "passing_grade": 50,
            }
        ]
    )
    mentors = pd.DataFrame(
        [
            {
                "mentor_id": "MNT001",
                "mentor_name": "Dr. Anita Sharma",
                "department": "Data Science",
            }
        ]
    )
    students = pd.DataFrame(
        [
            {
                "student_id": "STU0001",
                "student_name": "Aarav Mehta",
                "batch": "BATCH-2024-A",
                "course_enrolled": "CRS001",
                "enrollment_date": "2024-09-01",
                "current_module": 6,
                "mentor_id": "MNT001",
            },
            {
                "student_id": "STU0002",
                "student_name": "Diya Nair",
                "batch": "BATCH-2024-A",
                "course_enrolled": "CRS001",
                "enrollment_date": "2024-09-01",
                "current_module": 4,
                "mentor_id": "MNT001",
            },
        ]
    )
    assessments = pd.DataFrame(
        [
            {
                "assessment_id": "ASM000001",
                "student_id": "STU0001",
                "course_id": "CRS001",
                "module": 1,
                "type": "quiz",
                "max_score": 100,
                "scored": 90.0,
                "due_date": "2024-10-01",
                "submitted_date": "2024-10-01",
            },
            {
                "assessment_id": "ASM000002",
                "student_id": "STU0001",
                "course_id": "CRS001",
                "module": 1,
                "type": "assignment",
                "max_score": 100,
                "scored": 85.0,
                "due_date": "2024-10-05",
                "submitted_date": "2024-10-05",
            },
            {
                "assessment_id": "ASM000003",
                "student_id": "STU0001",
                "course_id": "CRS001",
                "module": 2,
                "type": "project",
                "max_score": 100,
                "scored": 80.0,
                "due_date": "2024-10-10",
                "submitted_date": "2024-10-10",
            },
            {
                "assessment_id": "ASM000004",
                "student_id": "STU0001",
                "course_id": "CRS001",
                "module": 2,
                "type": "exam",
                "max_score": 100,
                "scored": 88.0,
                "due_date": "2024-10-15",
                "submitted_date": "2024-10-15",
            },
            {
                "assessment_id": "ASM000005",
                "student_id": "STU0002",
                "course_id": "CRS001",
                "module": 1,
                "type": "quiz",
                "max_score": 100,
                "scored": 40.0,
                "due_date": "2024-10-01",
                "submitted_date": "2024-10-03",
            },
            {
                "assessment_id": "ASM000006",
                "student_id": "STU0002",
                "course_id": "CRS001",
                "module": 1,
                "type": "assignment",
                "max_score": 100,
                "scored": 45.0,
                "due_date": "2024-10-05",
                "submitted_date": "2024-10-07",
            },
            {
                "assessment_id": "ASM000007",
                "student_id": "STU0002",
                "course_id": "CRS001",
                "module": 2,
                "type": "project",
                "max_score": 100,
                "scored": 42.0,
                "due_date": "2024-10-10",
                "submitted_date": "2024-10-12",
            },
            {
                "assessment_id": "ASM000008",
                "student_id": "STU0002",
                "course_id": "CRS001",
                "module": 2,
                "type": "exam",
                "max_score": 100,
                "scored": 38.0,
                "due_date": "2024-10-15",
                "submitted_date": "2024-10-16",
            },
        ]
    )
    attendance = pd.DataFrame(
        [
            {"student_id": "STU0001", "date": "2024-10-01", "session_type": "lecture", "status": "present"},
            {"student_id": "STU0001", "date": "2024-10-02", "session_type": "lab", "status": "present"},
            {"student_id": "STU0002", "date": "2024-10-01", "session_type": "lecture", "status": "absent"},
            {"student_id": "STU0002", "date": "2024-10-02", "session_type": "lab", "status": "late"},
        ]
    )

    return {
        "students.csv": students.to_csv(index=False).encode("utf-8"),
        "courses.csv": courses.to_csv(index=False).encode("utf-8"),
        "mentors.csv": mentors.to_csv(index=False).encode("utf-8"),
        "assessments.csv": assessments.to_csv(index=False).encode("utf-8"),
        "attendance.csv": attendance.to_csv(index=False).encode("utf-8"),
    }


def _make_zip_bytes(file_map: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in file_map.items():
            zf.writestr(name, content)
    return buf.getvalue()


class _FakeUploadedFile:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class TestDatasetManager(unittest.TestCase):
    def test_valid_zip_extraction_and_validation(self):
        sample = _build_sample_csv_bytes()
        zip_bytes = _make_zip_bytes(sample)
        extracted, ext_errors = extract_uploaded_csvs_from_zip(zip_bytes)
        self.assertEqual(ext_errors, [])
        self.assertEqual(set(extracted.keys()), set(REQUIRED_DATASET_FILES))

        dfs, val_errors, _ = validate_dataset_bundle(extracted)
        self.assertEqual(val_errors, [])
        self.assertEqual(len(dfs["students.csv"]), 2)

    def test_valid_individual_files_extraction(self):
        sample = _build_sample_csv_bytes()
        fake_files = [_FakeUploadedFile(k, v) for k, v in sample.items()]
        extracted, errors = extract_uploaded_csvs_from_files(fake_files)
        self.assertEqual(errors, [])
        self.assertEqual(set(extracted.keys()), set(REQUIRED_DATASET_FILES))

    def test_invalid_zip_and_missing_files_rejected(self):
        _, bad_zip_errors = extract_uploaded_csvs_from_zip(b"not-a-zip")
        self.assertTrue(any("Invalid ZIP archive" in e for e in bad_zip_errors))

        partial = _build_sample_csv_bytes()
        del partial["attendance.csv"]
        _, missing_errors = extract_uploaded_csvs_from_zip(_make_zip_bytes(partial))
        self.assertTrue(any("attendance.csv" in e for e in missing_errors))

    def test_oversized_zip_is_rejected_before_member_reads(self):
        zip_bytes = _make_zip_bytes(_build_sample_csv_bytes())
        with patch("engine.dataset_manager.MAX_UNCOMPRESSED_ZIP_BYTES", 1):
            with patch("zipfile.ZipFile.read", side_effect=AssertionError("ZIP member read")):
                extracted, errors = extract_uploaded_csvs_from_zip(zip_bytes)
        self.assertEqual(extracted, {})
        self.assertTrue(any("maximum uncompressed size" in error for error in errors))

    def test_invalid_columns_duplicates_and_types_rejected(self):
        bad_cols = _build_sample_csv_bytes()
        bad_cols["mentors.csv"] = b"mentor_id,mentor_name\nMNT001,Dr. Test\n"
        _, errors, _ = validate_dataset_bundle(bad_cols)
        self.assertTrue(any("department" in e for e in errors))

        dup_ids = _build_sample_csv_bytes()
        df = pd.read_csv(io.BytesIO(dup_ids["students.csv"]))
        df.loc[1, "student_id"] = "STU0001"
        dup_ids["students.csv"] = df.to_csv(index=False).encode("utf-8")
        _, errors, _ = validate_dataset_bundle(dup_ids)
        self.assertTrue(any("duplicate" in e.lower() for e in errors))

        bad_cat = _build_sample_csv_bytes()
        att = pd.read_csv(io.BytesIO(bad_cat["attendance.csv"]))
        att.loc[0, "status"] = "excused"
        bad_cat["attendance.csv"] = att.to_csv(index=False).encode("utf-8")
        _, errors, _ = validate_dataset_bundle(bad_cat)
        self.assertTrue(any("invalid value" in e.lower() for e in errors))

    def test_atomic_save_never_partially_replaces_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "active"
            valid = _build_sample_csv_bytes()
            save_dataset_atomically(valid, target_dir=target, source_label="initial")
            original_students = (target / "students.csv").read_bytes()

            invalid = _build_sample_csv_bytes()
            invalid["courses.csv"] = b"course_id\nCRS001\n"
            with self.assertRaises(ValueError):
                save_dataset_atomically(invalid, target_dir=target, source_label="bad")

            self.assertEqual((target / "students.csv").read_bytes(), original_students)
            meta = get_dataset_metadata(target)
            self.assertIsNotNone(meta)
            self.assertEqual(meta["source"], "initial")

    def test_engine_reload_recalculates_metrics_and_queries(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            sample = _build_sample_csv_bytes()
            save_dataset_atomically(sample, target_dir=data_dir, source_label="v1")

            with patch.dict(os.environ, {"GOOGLE_API_KEY": ""}, clear=False):
                import streamlit as st

                with patch.object(st, "secrets", {}):
                    engine = SkillBridgeEngine(data_dir=data_dir)
                self.assertEqual(engine.student_count, 2)
                red_res = engine.answer("How many students have a Red alert?")
                self.assertEqual(red_res["final_answer"], 1.0)
                low_res = engine.answer(
                    "Show the 5 students with the lowest weighted attendance, including their student IDs, names, and percentages"
                )
                self.assertEqual([r["student_id"] for r in low_res["records"]], ["STU0002", "STU0001"])

                # Replace with a 3-student dataset where STU0003 has 0% attendance
                s3 = pd.read_csv(io.BytesIO(sample["students.csv"]))
                s3.loc[len(s3)] = {
                    "student_id": "STU0003",
                    "student_name": "Kabir Verma",
                    "batch": "BATCH-2024-A",
                    "course_enrolled": "CRS001",
                    "enrollment_date": "2024-09-01",
                    "current_module": 2,
                    "mentor_id": "MNT001",
                }
                att3 = pd.read_csv(io.BytesIO(sample["attendance.csv"]))
                att3.loc[len(att3)] = {
                    "student_id": "STU0003",
                    "date": "2024-10-01",
                    "session_type": "lab",
                    "status": "absent",
                }
                updated = dict(sample)
                updated["students.csv"] = s3.to_csv(index=False).encode("utf-8")
                updated["attendance.csv"] = att3.to_csv(index=False).encode("utf-8")
                save_dataset_atomically(updated, target_dir=data_dir, source_label="v2")

                engine.reload_dataset(data_dir)
                self.assertEqual(engine.student_count, 3)
                self.assertEqual(engine.answer("How many students have a Red alert?")["final_answer"], 2.0)
                low_v2 = engine.answer(
                    "Show the 5 students with the lowest weighted attendance, including their student IDs, names, and percentages"
                )
                self.assertEqual(low_v2["records"][0]["student_id"], "STU0003")
                self.assertEqual(low_v2["records"][0]["weighted_attendance_pct"], 0.0)


class TestDatasetManagerUI(unittest.TestCase):
    def test_streamlit_dataset_upload_and_reload(self):
        import streamlit as st

        with tempfile.TemporaryDirectory() as tmp:
            active_dir = Path(tmp) / "Dataset"
            shutil.copytree("Dataset", active_dir)

            app_path = str(Path(__file__).resolve().parent.parent / "app" / "main.py")
            with patch.dict(os.environ, {"SKILLBRIDGE_DATA_DIR": str(active_dir), "GOOGLE_API_KEY": ""}, clear=False):
                secrets_patch = patch.object(st, "secrets", {})
                secrets_patch.start()
                self.addCleanup(secrets_patch.stop)
                at = AppTest.from_file(app_path, default_timeout=30).run()
                self.assertFalse(at.exception)
                self.assertEqual(at.metric[0].value, "800")

                # Validate invalid ZIP upload in UI does not crash or replace data
                at.file_uploader(key="dataset_zip_uploader").upload("bad.zip", b"not-a-zip").run(timeout=30)
                self.assertFalse(at.exception)
                self.assertTrue(any("Invalid ZIP archive" in e.value for e in at.error))
                self.assertEqual(at.metric[0].value, "800")

                # Upload valid 2-student ZIP, confirm, and apply
                zip_bytes = _make_zip_bytes(_build_sample_csv_bytes())
                at.file_uploader(key="dataset_zip_uploader").upload("valid.zip", zip_bytes).run(timeout=30)
                self.assertFalse(at.exception)
                self.assertTrue(any("passed schema, type, and integrity validation" in s.value for s in at.success))

                at.checkbox(key="confirm_dataset_replace").check().run(timeout=30)
                at.button(key="apply_dataset_button").click().run(timeout=30)
                self.assertFalse(at.exception)
                self.assertEqual(at.metric[0].value, "2")

                # Verify AI Assistant uses the newly uploaded 2-student dataset
                at.text_area(key="ai_question").set_value(
                    "Show the 5 students with the lowest weighted attendance, including their student IDs, names, and percentages"
                )
                at.button(key="ai_submit").click().run(timeout=30)
                self.assertFalse(at.exception)
                result_df = next(
                    df.value
                    for df in at.dataframe
                    if "Weighted Attendance (%)" in df.value.columns
                )
                self.assertEqual(list(result_df["Student ID"]), ["STU0002", "STU0001"])
                self.assertEqual(
                    list(result_df.columns),
                    ["Student ID", "Student Name", "Weighted Attendance (%)"],
                )

                at.text_area(key="ai_question").set_value(
                    "What is STU0001's alert status?"
                )
                at.button(key="ai_submit").click().run(timeout=30)
                self.assertFalse(at.exception)
                result_df = next(
                    df.value
                    for df in at.dataframe
                    if "Student Name" in df.value.columns
                )
                self.assertEqual(
                    list(result_df.columns),
                    ["Student ID", "Student Name", "Alert Status"],
                )
                self.assertEqual(result_df.iloc[0]["Student ID"], "STU0001")

                at.text_area(key="ai_question").set_value(
                    "Show details about STU0001"
                )
                at.button(key="ai_submit").click().run(timeout=30)
                self.assertFalse(at.exception)
                result_df = next(
                    df.value
                    for df in at.dataframe
                    if "Student Name" in df.value.columns
                )
                self.assertEqual(
                    list(result_df.columns),
                    [
                        "Student ID",
                        "Student Name",
                        "Batch",
                        "Course",
                        "Current Module",
                        "Mentor",
                        "Grade",
                        "Weighted Attendance (%)",
                        "Alert Status",
                    ],
                )
                self.assertEqual(result_df.iloc[0]["Student ID"], "STU0001")

                category_queries = [
                    ("Show details for course CRS001", "Course ID"),
                    ("List all mentors", "Mentor Name"),
                    ("Show assessment records for STU0001", "Assessment ID"),
                    ("Show attendance records for STU0001", "Session Type"),
                ]
                for query, identifying_column in category_queries:
                    with self.subTest(query=query):
                        at.text_area(key="ai_question").set_value(query)
                        at.button(key="ai_submit").click().run(timeout=30)
                        self.assertFalse(at.exception)
                        result_df = next(
                            df.value
                            for df in at.dataframe
                            if identifying_column in df.value.columns
                        )
                        self.assertTrue(len(result_df) > 0)

                at.text_area(key="ai_question").set_value(
                    "How many assessments has student STU0001 completed?"
                )
                at.button(key="ai_submit").click().run(timeout=30)
                self.assertFalse(at.exception)
                self.assertTrue(
                    any(
                        success.value == "Answer: 4.0"
                        for success in at.success
                    )
                )
                assessment_table = next(
                    df.value
                    for df in at.dataframe
                    if "Assessment ID" in df.value.columns
                )
                self.assertEqual(len(assessment_table), 4)

                at.text_area(key="ai_question").set_value(
                    "Show details about STU9999"
                )
                at.button(key="ai_submit").click().run(timeout=30)
                self.assertFalse(at.exception)
                self.assertTrue(
                    any("not found" in info.value.lower() for info in at.info)
                )

                dataframe_count = len(at.dataframe)
                with patch.object(
                    SkillBridgeEngine,
                    "answer",
                    return_value={
                        "records": None,
                        "display_answer": "Attendance policies require regular participation.",
                        "answerable": 0,
                        "lookup_value": -1.0,
                        "rule_value": -1.0,
                        "final_answer": -1.0,
                        "policy_search_available": False,
                        "policy_answer_error": None,
                        "policy_evidence": [],
                    },
                ):
                    at.text_area(key="ai_question").set_value(
                        "What does the attendance policy say?"
                    )
                    at.button(key="ai_submit").click().run(timeout=30)
                self.assertFalse(at.exception)
                self.assertEqual(len(at.dataframe), dataframe_count)
                self.assertTrue(
                    any(
                        success.value
                        == "Attendance policies require regular participation."
                        for success in at.success
                    )
                )


if __name__ == "__main__":
    unittest.main()
