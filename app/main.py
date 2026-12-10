from pathlib import Path
import re
import sys

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from engine.dataset_manager import (
    MAX_UNCOMPRESSED_ZIP_BYTES,
    REQUIRED_DATASET_FILES,
    extract_uploaded_csvs_from_files,
    extract_uploaded_csvs_from_zip,
    get_active_data_dir,
    get_dataset_metadata,
    save_dataset_atomically,
    validate_dataset_bundle,
)
from engine.skillbridge_engine import SkillBridgeEngine
from engine.student_metrics import ALERT_LABELS, calculate_student_metrics
DATA_DIR = BASE_DIR / "Dataset"
POLICY_DIR = BASE_DIR / "Policy Documents"
REFERENCE_DATE = pd.Timestamp("2025-01-15")

DATA_FILES = {
    "Students": "students.csv",
    "Courses": "courses.csv",
    "Mentors": "mentors.csv",
    "Assessments": "assessments.csv",
    "Attendance": "attendance.csv",
}

REQUIRED_COLUMNS = {
    "Students": [
        "student_id",
        "student_name",
        "batch",
        "course_enrolled",
        "enrollment_date",
        "current_module",
        "mentor_id",
    ],
    "Courses": ["course_id", "course_name", "total_modules", "passing_grade"],
    "Mentors": ["mentor_id", "mentor_name", "department"],
    "Assessments": ["student_id", "type", "scored", "max_score"],
    "Attendance": ["student_id", "session_type", "status"],
}

STUDENT_RECORD_COLUMNS = {
    "student_id": "Student ID",
    "student_name": "Student Name",
    "batch": "Batch",
    "course_name": "Course",
    "current_module": "Current Module",
    "mentor_name": "Mentor",
    "mentor_id": "Mentor ID",
    "grade": "Grade",
    "weighted_attendance_pct": "Weighted Attendance (%)",
    "alert": "Alert Status",
}

RECORD_COLUMN_LABELS = {
    **STUDENT_RECORD_COLUMNS,
    "course_id": "Course ID",
    "course_name": "Course Name",
    "total_modules": "Total Modules",
    "total_sessions": "Total Sessions",
    "passing_grade": "Passing Grade",
    "mentor_name": "Mentor Name",
    "department": "Department",
    "assessment_id": "Assessment ID",
    "type": "Assessment Type",
    "module": "Module",
    "max_score": "Max Score",
    "scored": "Score",
    "due_date": "Due Date",
    "submitted_date": "Submitted Date",
    "date": "Date",
    "session_type": "Session Type",
    "status": "Status",
}


st.set_page_config(
    page_title="SkillBridge academic intelligence",
    page_icon=":material/dashboard:",
    layout="wide",
)


def format_student_records(records: list[dict], query: str) -> pd.DataFrame:
    """Select and label fields relevant to a deterministic student-record query."""
    records_df = pd.DataFrame.from_records(records)
    available_columns = [
        column for column in STUDENT_RECORD_COLUMNS if column in records_df.columns
    ]
    if "mentor_name" in available_columns and "mentor_id" in available_columns:
        available_columns.remove("mentor_id")
    query_lower = query.lower()

    if "details" in query_lower or "detail" in query_lower:
        selected_columns = available_columns
    else:
        selected_columns = ["student_id", "student_name"]
        relevant_fields = (
            ("batch", ("batch",)),
            ("course_name", ("course", "enrolled")),
            ("current_module", ("module",)),
            ("mentor_name", ("mentor",)),
            ("mentor_id", ("mentor",)),
            ("grade", ("grade", "grades", "score", "marks")),
            (
                "weighted_attendance_pct",
                ("attendance",),
            ),
            ("alert", ("alert",)),
        )
        for field, query_terms in relevant_fields:
            if any(term in query_lower for term in query_terms):
                selected_columns.append(field)

        for field in ("batch", "course_name"):
            if field in available_columns and any(
                str(value).lower() in query_lower
                for value in records_df[field].dropna().unique()
                if str(value).strip()
            ):
                selected_columns.append(field)
        if (
            "course_name" in available_columns
            and re.search(r"\bCRS\d+\b", query, re.I)
        ):
            selected_columns.append("course_name")

        selected_columns = [
            field
            for field in dict.fromkeys(selected_columns)
            if field in available_columns
            and not (
                field == "mentor_id"
                and "mentor_name" in selected_columns
                and "mentor_name" in available_columns
            )
        ]
        if len(selected_columns) == 2:
            selected_columns = available_columns

    display = records_df[selected_columns].rename(columns=STUDENT_RECORD_COLUMNS)
    return display


def format_structured_records(
    records: list[dict], category: str, query: str
) -> pd.DataFrame:
    if category == "students":
        return format_student_records(records, query)

    records_df = pd.DataFrame.from_records(records)
    category_columns = {
        "courses": [
            "course_id",
            "course_name",
            "total_modules",
            "total_sessions",
            "passing_grade",
        ],
        "mentors": ["mentor_id", "mentor_name", "department"],
        "assessments": [
            "assessment_id",
            "student_id",
            "course_id",
            "module",
            "type",
            "scored",
            "max_score",
            "due_date",
            "submitted_date",
        ],
        "attendance": ["student_id", "date", "session_type", "status"],
    }
    columns = [
        column
        for column in category_columns.get(category, records_df.columns)
        if column in records_df.columns
    ]
    query_lower = query.lower()

    if category == "courses" and "passing grade" in query_lower:
        columns = ["course_id", "course_name", "passing_grade"]
    elif category == "courses" and "module" in query_lower:
        columns = [
            column
            for column in ("course_id", "course_name", "total_modules", "total_sessions")
            if column in records_df.columns
        ]
    elif category == "assessments" and any(
        term in query_lower for term in ("score", "scored", "marks", "grade")
    ):
        columns = [
            column
            for column in (
                "assessment_id",
                "student_id",
                "type",
                "scored",
                "max_score",
            )
            if column in records_df.columns
        ]
    elif category == "assessments" and "module" in query_lower:
        columns = [
            column
            for column in ("assessment_id", "student_id", "course_id", "module", "type")
            if column in records_df.columns
        ]

    return records_df[columns].rename(columns=RECORD_COLUMN_LABELS)


@st.cache_data(ttl="1h")
def load_data(data_dir_str: str | None = None) -> dict[str, pd.DataFrame]:
    active_dir = Path(data_dir_str) if data_dir_str else get_active_data_dir(DATA_DIR)
    data: dict[str, pd.DataFrame] = {}
    for name, filename in DATA_FILES.items():
        path = active_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset: {filename}")
        df = pd.read_csv(path)
        missing_cols = [col for col in REQUIRED_COLUMNS[name] if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Missing required column(s) in {filename}: {', '.join(missing_cols)}"
            )
        data[name] = df
    return data


@st.cache_data(ttl="1h")
def build_student_summary(
    students: pd.DataFrame,
    courses: pd.DataFrame,
    mentors: pd.DataFrame,
    assessments: pd.DataFrame,
    attendance: pd.DataFrame,
) -> pd.DataFrame:
    summary = students.merge(courses, left_on="course_enrolled", right_on="course_id", how="left")
    summary = summary.merge(mentors, on="mentor_id", how="left")
    metrics = calculate_student_metrics(students, assessments, attendance).rename(
        columns={"weighted_att": "weighted_attendance_pct"}
    )
    summary = summary.merge(metrics.reset_index(), on="student_id", how="left")

    summary["enrollment_date"] = pd.to_datetime(summary["enrollment_date"])
    weeks_since_enrollment = (REFERENCE_DATE - summary["enrollment_date"]).dt.days / 7
    summary["expected_module"] = (
        weeks_since_enrollment / 3
    ).clip(lower=0).clip(upper=summary["total_modules"])

    def progress_status(row: pd.Series) -> str:
        difference = row["current_module"] - row["expected_module"]
        if difference >= 0:
            return "On track"
        if difference >= -1:
            return "Slightly behind"
        if difference >= -3:
            return "Behind"
        return "At risk"

    summary["progress_status"] = summary.apply(progress_status, axis=1)
    summary["completion_pct"] = (
        summary["current_module"] / summary["total_modules"].replace(0, pd.NA)
    ).fillna(0) * 100

    summary["alert"] = summary["alert"].map(ALERT_LABELS)
    summary["passing"] = summary["grade"] >= summary["passing_grade"]
    return summary


@st.cache_data(ttl="1h")
def load_policies() -> list[tuple[str, str]]:
    policies: list[tuple[str, str]] = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        policies.append((path.stem.replace("_", " ").title(), path.read_text(encoding="utf-8")))
    return policies
@st.cache_resource
def load_skillbridge_engine(data_dir_str: str | None = None):
    active_dir = Path(data_dir_str) if data_dir_str else get_active_data_dir(DATA_DIR)
    return SkillBridgeEngine(data_dir=active_dir)

try:
    active_data_dir = get_active_data_dir(DATA_DIR)
    data = load_data(str(active_data_dir))
    students = data["Students"]
    courses = data["Courses"]
    mentors = data["Mentors"]
    assessments = data["Assessments"]
    attendance = data["Attendance"]

    summary = build_student_summary(students, courses, mentors, assessments, attendance)

    st.title("SkillBridge", icon=":material/dashboard:")
    st.subheader("Student Academic Intelligence")
    st.caption("Policy-aware student performance, attendance, and progress overview")

    with st.sidebar:
        st.header("Dashboard filters", icon=":material/filter_alt:")
        batch = st.selectbox(
            "Batch",
            ["All batches", *sorted(summary["batch"].dropna().unique())],
            key="batch_filter",
        )
        course = st.selectbox(
            "Course",
            ["All courses", *sorted(summary["course_name"].dropna().unique())],
            key="course_filter",
        )
        alert = st.segmented_control(
            "Alert",
            ["All", "Red", "Yellow", "Orange", "Green"],
            default="All",
            key="alert_filter",
        )
        search = st.text_input(
            "Find a student",
            placeholder="Name or student ID",
            key="student_search",
            type="search",
        )
        st.caption("Reference date: January 15, 2025")

    filtered = summary.copy()
    if batch != "All batches":
        filtered = filtered[filtered["batch"] == batch]
    if course != "All courses":
        filtered = filtered[filtered["course_name"] == course]
    if alert != "All":
        filtered = filtered[filtered["alert"] == alert]
    if search.strip():
        needle = search.strip().lower()
        filtered = filtered[
            filtered["student_name"].str.lower().str.contains(needle, na=False)
            | filtered["student_id"].str.lower().str.contains(needle, na=False)
        ]

    metric_row = st.container(horizontal=True)
    with metric_row:
        st.metric("Students", f"{len(filtered):,}", border=True)
        st.metric(
            "Average grade",
            f"{filtered['grade'].mean():.1f}" if not filtered.empty else "0.0",
            border=True,
        )
        st.metric(
            "Average attendance",
            f"{filtered['weighted_attendance_pct'].mean():.1f}%"
            if not filtered.empty
            else "0.0%",
            border=True,
        )
        red_count = int((filtered["alert"] == "Red").sum())
        st.metric("Red alerts", f"{red_count:,}", border=True)

    overview_tab, students_tab, policies_tab, assistant_tab, dataset_tab = st.tabs(
    [
        ":material/analytics: Overview",
        ":material/group: Students",
        ":material/menu_book: Policies",
        ":material/smart_toy: AI Assistant",
        ":material/upload_file: Dataset Manager",
    ]
)

    with overview_tab:
        if filtered.empty:
            st.info("No students match the selected filters.")
        else:
            chart_col, alert_col = st.columns(2)

            with chart_col:
                with st.container(border=True):
                    st.subheader("Completion by batch", divider=False)
                    batch_progress = (
                        filtered.groupby("batch", as_index=False)["completion_pct"]
                        .mean()
                        .rename(columns={"completion_pct": "completion"})
                        .sort_values("batch")
                    )
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis", "valueFormatter": "%,d"},
                            "dataset": {"source": batch_progress},
                            "xAxis": {"type": "category"},
                            "yAxis": {"type": "value", "min": 0, "max": 100},
                            "series": [
                                {
                                    "type": "bar",
                                    "encode": {"x": "batch", "y": "completion"},
                                }
                            ],
                        },
                        height=300,
                        alt="Average course completion percentage by batch",
                        key="batch_completion_chart",
                    )

            with alert_col:
                with st.container(border=True):
                    st.subheader("Alert distribution", divider=False)
                    alert_order = ["Green", "Orange", "Yellow", "Red"]
                    alert_counts = (
                        filtered["alert"].value_counts().reindex(alert_order, fill_value=0)
                    )
                    alert_data = pd.DataFrame(
                        {
                            "alert": alert_counts.index,
                            "students": alert_counts.values,
                        }
                    )
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "item"},
                            "legend": {"bottom": 0},
                            "dataset": {"source": alert_data},
                            "series": [
                                {
                                    "type": "pie",
                                    "radius": ["42%", "68%"],
                                    "encode": {"itemName": "alert", "value": "students"},
                                }
                            ],
                        },
                        height=300,
                        alt="Student count by red, yellow, orange, and green alert status",
                        key="alert_distribution_chart",
                    )

            status_counts = filtered["progress_status"].value_counts()
            st.subheader("Progress status")
            status_col1, status_col2, status_col3, status_col4 = st.columns(4)
            for column, status in zip(
                [status_col1, status_col2, status_col3, status_col4],
                ["On track", "Slightly behind", "Behind", "At risk"],
                strict=True,
            ):
                column.metric(status, int(status_counts.get(status, 0)), border=True)

    with students_tab:
        st.subheader(f"{len(filtered):,} students")
        display = filtered[
            [
                "student_id",
                "student_name",
                "batch",
                "course_name",
                "current_module",
                "completion_pct",
                "grade",
                "weighted_attendance_pct",
                "progress_status",
                "alert",
                "mentor_name",
            ]
        ].rename(
            columns={
                "student_id": "Student ID",
                "student_name": "Student",
                "batch": "Batch",
                "course_name": "Course",
                "current_module": "Current module",
                "completion_pct": "Completion %",
                "grade": "Grade",
                "weighted_attendance_pct": "Attendance %",
                "progress_status": "Progress",
                "alert": "Alert",
                "mentor_name": "Mentor",
            }
        )

        st.dataframe(
            display,
            column_config={
                "Completion %": st.column_config.ProgressColumn(
                    "Completion",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%",
                ),
                "Grade": st.column_config.NumberColumn("Grade", format="%.1f"),
                "Attendance %": st.column_config.NumberColumn(
                    "Attendance",
                    format="%.1f%%",
                ),
            },
            hide_index=True,
            height=520,
            alt="Filtered student academic, attendance, progress, and alert results",
        )

        csv = display.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download filtered data",
            csv,
            "skillbridge_students.csv",
            "text/csv",
            icon=":material/download:",
            width="content",
        )

    with policies_tab:
        policies = load_policies()
        query = st.text_input(
            "Search policies",
            placeholder="Try attendance, grading, or parent calls",
            key="policy_search",
            type="search",
        )

        matching = policies
        if query.strip():
            needle = query.strip().lower()
            matching = [
                (title, text)
                for title, text in policies
                if needle in text.lower() or needle in title.lower()
            ]

        if not matching:
            st.info("No policy matches that search.")
        for title, text in matching:
            with st.expander(title, icon=":material/article:"):
                st.markdown(text)

    with assistant_tab:
        st.subheader("Ask SkillBridge AI")
        st.write(
            "Ask questions about student grades, attendance, "
            "academic progress, alerts, and academic policies."
        )

        question = st.text_area(
            "Your question",
            placeholder="Enter your academic question here...",
            key="ai_question",
        )

        if st.button("Generate Answer", type="primary", key="ai_submit"):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                try:
                    with st.spinner("SkillBridge is thinking..."):
                        engine = load_skillbridge_engine(str(active_data_dir))
                        result = engine.answer(question)

                    st.subheader("Answer")

                    if result.get("records") is not None:
                        records = result["records"]
                        scalar_answer = result.get("scalar_answer")
                        if scalar_answer is not None:
                            st.success(f"Answer: {scalar_answer}")

                        if records:
                            category = result.get("record_category", "students")
                            if scalar_answer is None:
                                summary = (
                                    f"Showing {len(records)} student record(s)."
                                    if category == "students"
                                    else result.get("display_answer")
                                    or f"Found {len(records)} matching record(s)."
                                )
                                st.caption(summary)
                            records_df = format_structured_records(
                                records, category, question
                            )
                            st.dataframe(
                                records_df,
                                column_config={
                                    "Weighted Attendance (%)": st.column_config.NumberColumn(
                                        "Weighted Attendance (%)",
                                        format="%.2f%%",
                                    ),
                                    "Grade": st.column_config.NumberColumn(
                                        "Grade",
                                        format="%.2f",
                                    ),
                                    "Score": st.column_config.NumberColumn(
                                        "Score",
                                        format="%.2f",
                                    ),
                                    "Max Score": st.column_config.NumberColumn(
                                        "Max Score",
                                        format="%.2f",
                                    ),
                                    "Student ID": st.column_config.TextColumn(
                                        "Student ID",
                                        pinned=True,
                                    ),
                                    "Course ID": st.column_config.TextColumn(
                                        "Course ID",
                                        pinned=True,
                                    ),
                                },
                                hide_index=True,
                                width="stretch",
                                alt=(
                                    f"{category.title()} records matching the AI assistant query"
                                ),
                            )
                        else:
                            st.info(
                                result.get("display_answer")
                                or "No matching student records found."
                            )
                    elif result.get("display_answer"):
                        st.success(result["display_answer"])
                    elif result["answerable"] == 0:
                        if result.get("policy_answer_error"):
                            st.warning(result["policy_answer_error"])
                        else:
                            st.warning(
                                "The structured engine could not answer this question, "
                                "and no grounded policy answer is available."
                            )
                    else:
                        st.success(str(result["final_answer"]))

                    with st.expander("View structured result"):
                        st.json({
                            "answerable": result["answerable"],
                            "lookup_value": result["lookup_value"],
                            "rule_value": result["rule_value"],
                            "final_answer": result["final_answer"],
                        })

                    if result["answerable"] == 0:
                        st.subheader("Policy Evidence")

                        if result["policy_search_available"]:
                            evidence = result["policy_evidence"]

                            if evidence:
                                for item in evidence:
                                    with st.expander(item["source"]):
                                        st.write(item["text"])
                                        st.caption(
                                            f"Similarity: {item['score']:.3f}"
                                        )
                            elif not result.get("policy_answer_error"):
                                st.info("No matching policy passages found.")
                        elif not result.get("policy_answer_error"):
                            st.warning(
                                "Policy search is unavailable. "
                                "Configure GOOGLE_API_KEY as an environment variable "
                                "or in Streamlit secrets."
                            )

                except Exception as error:
                    st.error("The AI engine encountered an error.")
                    st.exception(error)

    with dataset_tab:
        st.subheader("Dataset manager")
        st.write(
            "Upload a complete set of academic CSV files (individually or as a ZIP archive) "
            "to validate, preview, and replace the active SkillBridge dataset."
        )

        if "dataset_upload_success" in st.session_state:
            st.success(st.session_state.pop("dataset_upload_success"))

        metadata = get_dataset_metadata(active_data_dir)
        with st.container(border=True):
            st.markdown(f"**Active dataset directory:** `{active_data_dir}`")
            if metadata:
                st.caption(
                    f"Last replaced (UTC): {metadata.get('updated_at_utc', 'Unknown')} "
                    f"(source: {metadata.get('source', 'upload')})"
                )
            current_counts = pd.DataFrame(
                [
                    {"File": DATA_FILES[label], "Rows": len(df)}
                    for label, df in data.items()
                ]
            )
            st.dataframe(
                current_counts,
                hide_index=True,
                width="content",
                alt="Row counts of the currently active dataset CSV files",
            )
            st.info(
                "Uploaded datasets are saved persistently to the active dataset directory "
                "for the running app instance. On Streamlit Community Cloud, local container "
                "storage is ephemeral and resets on app restarts or redeployments unless "
                "SKILLBRIDGE_DATA_DIR points to mounted persistent storage."
            )

        upload_mode = st.segmented_control(
            "Upload format",
            ["ZIP archive", "Individual CSV files"],
            default="ZIP archive",
            key="dataset_upload_mode",
        )

        extracted_files: dict[str, bytes] = {}
        extraction_errors: list[str] = []
        source_label = "upload"

        if upload_mode == "ZIP archive":
            zip_file = st.file_uploader(
                "Upload dataset ZIP archive",
                type=["zip"],
                key="dataset_zip_uploader",
                help=(
                    "ZIP archive containing all 5 required CSV files: "
                    + ", ".join(REQUIRED_DATASET_FILES)
                    + f". Maximum uncompressed size: "
                    f"{MAX_UNCOMPRESSED_ZIP_BYTES // (1024 * 1024)} MiB."
                ),
            )
            if zip_file is not None:
                source_label = f"zip:{zip_file.name}"
                extracted_files, extraction_errors = extract_uploaded_csvs_from_zip(
                    zip_file.getvalue()
                )
        else:
            csv_files = st.file_uploader(
                "Upload all 5 required CSV files",
                type=["csv"],
                accept_multiple_files=True,
                key="dataset_csv_uploader",
                help="Select students.csv, courses.csv, mentors.csv, assessments.csv, and attendance.csv.",
            )
            if csv_files:
                source_label = "csv_files"
                extracted_files, extraction_errors = extract_uploaded_csvs_from_files(
                    csv_files
                )

        if extraction_errors:
            for err in extraction_errors:
                st.error(err)
        elif extracted_files:
            preview_dfs, val_errors, val_warnings = validate_dataset_bundle(extracted_files)
            if val_errors:
                for err in val_errors:
                    st.error(err)
            else:
                st.success("All 5 dataset files passed schema, type, and integrity validation.")
                for warn in val_warnings:
                    st.warning(warn)

                summary_rows = pd.DataFrame(
                    [
                        {
                            "File": name,
                            "Rows": len(preview_dfs[name]),
                            "Columns": len(preview_dfs[name].columns),
                        }
                        for name in REQUIRED_DATASET_FILES
                    ]
                )
                st.dataframe(
                    summary_rows,
                    hide_index=True,
                    width="content",
                    alt="Summary of validated uploaded CSV files",
                )

                preview_choice = st.selectbox(
                    "Preview uploaded file",
                    list(REQUIRED_DATASET_FILES),
                    key="dataset_preview_table",
                )
                st.dataframe(
                    preview_dfs[preview_choice].head(10),
                    hide_index=True,
                    alt="Preview of the first 10 rows of the selected uploaded CSV file",
                )

                confirm_replace = st.checkbox(
                    "I confirm I want to replace the active dataset with these uploaded files.",
                    key="confirm_dataset_replace",
                )
                if st.button(
                    "Apply and reload dataset",
                    type="primary",
                    disabled=not confirm_replace,
                    key="apply_dataset_button",
                ):
                    try:
                        save_dataset_atomically(
                            extracted_files,
                            target_dir=active_data_dir,
                            source_label=source_label,
                        )
                        load_data.clear()
                        build_student_summary.clear()
                        engine = load_skillbridge_engine(str(active_data_dir))
                        engine.reload_dataset(active_data_dir)
                        st.session_state["dataset_upload_success"] = (
                            "Active dataset replaced, metrics recalculated, and AI engine reloaded."
                        )
                        st.rerun()
                    except Exception as error:
                        st.error(f"Failed to replace dataset: {error}")

except Exception as error:
    st.error("Unable to load the SkillBridge dashboard", icon=":material/error:")
    st.caption(str(error))
