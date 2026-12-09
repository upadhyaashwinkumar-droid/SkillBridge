"""
Dataset upload validation and persistent storage helpers for SkillBridge.
"""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = BASE_DIR / "Dataset"
METADATA_FILENAME = "dataset_metadata.json"
MAX_UNCOMPRESSED_ZIP_BYTES = 100 * 1024 * 1024

REQUIRED_DATASET_FILES = (
    "students.csv",
    "courses.csv",
    "mentors.csv",
    "assessments.csv",
    "attendance.csv",
)

DATASET_SCHEMAS = {
    "students.csv": {
        "required_columns": [
            "student_id",
            "student_name",
            "batch",
            "course_enrolled",
            "enrollment_date",
            "current_module",
            "mentor_id",
        ],
        "unique_id": "student_id",
        "date_columns": ["enrollment_date"],
        "numeric_columns": {"current_module": {"min": 0}},
        "categorical_columns": {},
    },
    "courses.csv": {
        "required_columns": [
            "course_id",
            "course_name",
            "total_modules",
            "total_sessions",
            "passing_grade",
        ],
        "unique_id": "course_id",
        "date_columns": [],
        "numeric_columns": {
            "total_modules": {"min": 1},
            "total_sessions": {"min": 1},
            "passing_grade": {"min": 0, "max": 100},
        },
        "categorical_columns": {},
    },
    "mentors.csv": {
        "required_columns": ["mentor_id", "mentor_name", "department"],
        "unique_id": "mentor_id",
        "date_columns": [],
        "numeric_columns": {},
        "categorical_columns": {},
    },
    "assessments.csv": {
        "required_columns": [
            "assessment_id",
            "student_id",
            "course_id",
            "module",
            "type",
            "max_score",
            "scored",
            "due_date",
            "submitted_date",
        ],
        "unique_id": "assessment_id",
        "date_columns": ["due_date", "submitted_date"],
        "numeric_columns": {
            "module": {"min": 0},
            "max_score": {"min": 0.0001},
            "scored": {"min": 0},
        },
        "categorical_columns": {
            "type": {"quiz", "assignment", "project", "exam"},
        },
    },
    "attendance.csv": {
        "required_columns": ["student_id", "date", "session_type", "status"],
        "unique_id": None,
        "date_columns": ["date"],
        "numeric_columns": {},
        "categorical_columns": {
            "session_type": {"lecture", "lab", "mentoring"},
            "status": {"present", "absent", "late"},
        },
    },
}


def get_active_data_dir(default_dir: Path | None = None) -> Path:
    """Return the active dataset directory, honoring SKILLBRIDGE_DATA_DIR if set."""
    env_dir = os.getenv("SKILLBRIDGE_DATA_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir.strip()).expanduser().resolve()
    return default_dir if default_dir is not None else DEFAULT_DATA_DIR


def extract_uploaded_csvs_from_zip(zip_bytes: bytes) -> tuple[dict[str, bytes], list[str]]:
    """Extract the 5 required CSV files from a ZIP archive in memory."""
    errors: list[str] = []
    extracted: dict[str, bytes] = {}

    if not zip_bytes:
        return extracted, ["Uploaded ZIP file is empty."]

    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            members = archive.infolist()
            uncompressed_size = sum(info.file_size for info in members)
            if uncompressed_size > MAX_UNCOMPRESSED_ZIP_BYTES:
                return {}, [
                    "ZIP archive exceeds the maximum uncompressed size "
                    f"of {MAX_UNCOMPRESSED_ZIP_BYTES} bytes."
                ]

            for info in members:
                if info.is_dir():
                    continue
                member_path = Path(info.filename)
                if any(part.startswith("__MACOSX") or part.startswith(".") for part in member_path.parts):
                    continue
                basename = member_path.name
                if basename not in REQUIRED_DATASET_FILES:
                    continue
                if basename in extracted:
                    errors.append(f"Duplicate '{basename}' found inside ZIP archive.")
                    continue
                extracted[basename] = archive.read(info.filename)
    except (zipfile.BadZipFile, OSError) as error:
        return {}, [f"Invalid ZIP archive: {error}"]

    missing = [name for name in REQUIRED_DATASET_FILES if name not in extracted]
    if missing:
        errors.append(f"ZIP archive is missing required CSV file(s): {', '.join(missing)}")

    return extracted, errors


def extract_uploaded_csvs_from_files(uploaded_files) -> tuple[dict[str, bytes], list[str]]:
    """Collect the 5 required CSV files from individual uploaded file objects."""
    errors: list[str] = []
    collected: dict[str, bytes] = {}

    for uploaded in uploaded_files:
        filename = Path(uploaded.name).name
        if filename not in REQUIRED_DATASET_FILES:
            errors.append(
                f"Unexpected file '{filename}'. Allowed files: {', '.join(REQUIRED_DATASET_FILES)}."
            )
            continue
        if filename in collected:
            errors.append(f"Duplicate file uploaded for '{filename}'.")
            continue
        collected[filename] = uploaded.getvalue()

    missing = [name for name in REQUIRED_DATASET_FILES if name not in collected]
    if missing:
        errors.append(f"Missing required CSV file(s): {', '.join(missing)}")

    return collected, errors


def validate_dataset_bundle(
    file_bytes_map: dict[str, bytes],
) -> tuple[dict[str, pd.DataFrame], list[str], list[str]]:
    """
    Validate all 5 CSV payloads for filenames, columns, types, missing values,
    duplicate IDs, and cross-file referential integrity.
    """
    dataframes: dict[str, pd.DataFrame] = {}
    errors: list[str] = []
    warnings: list[str] = []

    missing_files = [name for name in REQUIRED_DATASET_FILES if name not in file_bytes_map]
    if missing_files:
        errors.append(f"Missing required dataset file(s): {', '.join(missing_files)}")
        return dataframes, errors, warnings

    for filename in REQUIRED_DATASET_FILES:
        raw_bytes = file_bytes_map[filename]
        if not raw_bytes or not raw_bytes.strip():
            errors.append(f"{filename} is empty.")
            continue

        try:
            df = pd.read_csv(io.BytesIO(raw_bytes))
        except Exception as error:
            errors.append(f"Could not parse {filename} as CSV: {error}")
            continue

        if df.empty:
            errors.append(f"{filename} contains headers but 0 data rows.")
            continue

        schema = DATASET_SCHEMAS[filename]
        req_cols = schema["required_columns"]
        missing_cols = [col for col in req_cols if col not in df.columns]
        if missing_cols:
            errors.append(f"{filename} is missing required column(s): {', '.join(missing_cols)}")
            continue

        # Check missing values in required columns
        for col in req_cols:
            null_count = int(df[col].isna().sum())
            if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
                blank_count = int(df[col].dropna().astype(str).str.strip().eq("").sum())
                null_count += blank_count
            if null_count > 0:
                errors.append(
                    f"{filename} has {null_count} missing or blank value(s) in '{col}'."
                )

        # Check duplicate IDs
        unique_col = schema["unique_id"]
        if unique_col:
            dup_count = int(df[unique_col].duplicated().sum())
            if dup_count > 0:
                errors.append(
                    f"{filename} has {dup_count} duplicate value(s) in '{unique_col}'."
                )

        # Validate date columns
        for col in schema["date_columns"]:
            parsed = pd.to_datetime(df[col], errors="coerce")
            invalid_dates = int((parsed.isna() & df[col].notna()).sum())
            if invalid_dates > 0:
                errors.append(
                    f"{filename} has {invalid_dates} invalid date value(s) in '{col}'."
                )

        # Validate numeric columns and ranges
        for col, bounds in schema["numeric_columns"].items():
            numeric_vals = pd.to_numeric(df[col], errors="coerce")
            invalid_nums = int((numeric_vals.isna() & df[col].notna()).sum())
            if invalid_nums > 0:
                errors.append(
                    f"{filename} has {invalid_nums} non-numeric value(s) in '{col}'."
                )
                continue
            if "min" in bounds and (numeric_vals < bounds["min"]).any():
                bad_count = int((numeric_vals < bounds["min"]).sum())
                errors.append(
                    f"{filename} has {bad_count} value(s) in '{col}' below {bounds['min']}."
                )
            if "max" in bounds and (numeric_vals > bounds["max"]).any():
                bad_count = int((numeric_vals > bounds["max"]).sum())
                errors.append(
                    f"{filename} has {bad_count} value(s) in '{col}' above {bounds['max']}."
                )

        # Validate categorical columns
        for col, allowed_values in schema["categorical_columns"].items():
            observed = set(df[col].dropna().astype(str).str.strip())
            unexpected = sorted(observed - allowed_values)
            if unexpected:
                errors.append(
                    f"{filename} has invalid value(s) in '{col}': {', '.join(unexpected)} "
                    f"(expected one of: {', '.join(sorted(allowed_values))})."
                )

        dataframes[filename] = df

    # Cross-file referential integrity checks (only if all 5 parsed cleanly)
    if len(dataframes) == len(REQUIRED_DATASET_FILES) and not errors:
        student_ids = set(dataframes["students.csv"]["student_id"].astype(str))
        course_ids = set(dataframes["courses.csv"]["course_id"].astype(str))
        mentor_ids = set(dataframes["mentors.csv"]["mentor_id"].astype(str))

        missing_courses = set(dataframes["students.csv"]["course_enrolled"].astype(str)) - course_ids
        if missing_courses:
            errors.append(
                f"students.csv references unknown course_id(s): {', '.join(sorted(missing_courses)[:5])}"
            )

        missing_mentors = set(dataframes["students.csv"]["mentor_id"].astype(str)) - mentor_ids
        if missing_mentors:
            errors.append(
                f"students.csv references unknown mentor_id(s): {', '.join(sorted(missing_mentors)[:5])}"
            )

        missing_assess_students = set(dataframes["assessments.csv"]["student_id"].astype(str)) - student_ids
        if missing_assess_students:
            warnings.append(
                f"assessments.csv contains {len(missing_assess_students)} student_id(s) not present in students.csv."
            )

        missing_att_students = set(dataframes["attendance.csv"]["student_id"].astype(str)) - student_ids
        if missing_att_students:
            warnings.append(
                f"attendance.csv contains {len(missing_att_students)} student_id(s) not present in students.csv."
            )

    return dataframes, errors, warnings


def save_dataset_atomically(
    file_bytes_map: dict[str, bytes],
    target_dir: Path | None = None,
    source_label: str = "upload",
) -> Path:
    """
    Validate and atomically replace all 5 CSV files in target_dir.
    Never leaves a partially replaced dataset if validation or I/O fails.
    """
    dest_dir = Path(target_dir) if target_dir is not None else get_active_data_dir()
    dataframes, errors, _ = validate_dataset_bundle(file_bytes_map)
    if errors:
        raise ValueError("Dataset validation failed: " + "; ".join(errors))

    dest_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_label,
        "row_counts": {name: int(len(df)) for name, df in dataframes.items()},
    }

    with tempfile.TemporaryDirectory(dir=str(dest_dir.parent)) as tmp_root:
        tmp_path = Path(tmp_root)
        staging_dir = tmp_path / "staging"
        backup_dir = tmp_path / "backup"
        staging_dir.mkdir()
        backup_dir.mkdir()

        for filename in REQUIRED_DATASET_FILES:
            (staging_dir / filename).write_bytes(file_bytes_map[filename])
        (staging_dir / METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        # Back up existing files before swapping
        backed_up: list[str] = []
        for filename in (*REQUIRED_DATASET_FILES, METADATA_FILENAME):
            existing = dest_dir / filename
            if existing.exists():
                shutil.copy2(existing, backup_dir / filename)
                backed_up.append(filename)

        try:
            for filename in (*REQUIRED_DATASET_FILES, METADATA_FILENAME):
                shutil.move(str(staging_dir / filename), str(dest_dir / filename))
        except Exception:
            for filename in backed_up:
                backup_file = backup_dir / filename
                if backup_file.exists():
                    shutil.copy2(backup_file, dest_dir / filename)
            raise

    return dest_dir


def get_dataset_metadata(target_dir: Path | None = None) -> dict | None:
    """Return metadata about the active dataset if available."""
    dest_dir = Path(target_dir) if target_dir is not None else get_active_data_dir()
    meta_path = dest_dir / METADATA_FILENAME
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
