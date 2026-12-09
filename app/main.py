from pathlib import Path
import sys

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from engine.dataset_manager import (
    REQUIRED_DATASET_FILES,
    extract_uploaded_csvs_from_files,
    extract_uploaded_csvs_from_zip,
    get_active_data_dir,
    get_dataset_metadata,
    save_dataset_atomically,
    validate_dataset_bundle,
)
from engine.skillbridge_engine import SkillBridgeEngine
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


st.set_page_config(
    page_title="SkillBridge academic intelligence",
    page_icon=":material/dashboard:",
    layout="wide",
)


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
    weights = {"quiz": 0.20, "assignment": 0.30, "project": 0.25, "exam": 0.25}

    assessment_totals = (
        assessments.groupby(["student_id", "type"], as_index=False)
        .agg(scored=("scored", "sum"), max_score=("max_score", "sum"))
    )
    assessment_totals["component_average"] = (
        assessment_totals["scored"] / assessment_totals["max_score"].replace(0, pd.NA)
    ).fillna(0) * 100
    grade_table = assessment_totals.pivot(
        index="student_id", columns="type", values="component_average"
    ).reindex(columns=["quiz", "assignment", "project", "exam"]).fillna(0)

    grade = pd.Series(0.0, index=grade_table.index)
    for component, weight in weights.items():
        grade = grade + grade_table[component] * weight
    grades = grade.rename("grade").reset_index()

    attendance = attendance.copy()
    session_weights = {"lab": 1.5, "lecture": 1.0, "mentoring": 1.0}
    attendance["weight"] = attendance["session_type"].map(session_weights).fillna(1.0)
    attendance["present_credit"] = attendance["weight"].where(
        attendance["status"].eq("present"), 0.0
    )
    attendance["present_credit"] = attendance["present_credit"].where(
        ~attendance["status"].eq("late"),
        attendance["weight"] * 0.5,
    )
    attendance_summary = attendance.groupby("student_id").agg(
        weighted_present=("present_credit", "sum"),
        weighted_total=("weight", "sum"),
    )
    attendance_summary["weighted_attendance_pct"] = (
        attendance_summary["weighted_present"]
        / attendance_summary["weighted_total"].replace(0, pd.NA)
    ).fillna(0) * 100
    attendance_summary = attendance_summary["weighted_attendance_pct"].rename(
        "weighted_attendance_pct"
    ).reset_index()

    summary = students.merge(courses, left_on="course_enrolled", right_on="course_id", how="left")
    summary = summary.merge(mentors, on="mentor_id", how="left")
    summary = summary.merge(grades, on="student_id", how="left")
    summary = summary.merge(attendance_summary, on="student_id", how="left")
    summary["grade"] = summary["grade"].fillna(0)
    summary["weighted_attendance_pct"] = summary["weighted_attendance_pct"].fillna(0)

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

    def alert_status(row: pd.Series) -> str:
        if row["grade"] < 50 or row["weighted_attendance_pct"] < 60:
            return "Red"
        if row["grade"] < 65 or row["weighted_attendance_pct"] < 70:
            return "Yellow"
        if row["grade"] >= 75 and row["weighted_attendance_pct"] >= 75:
            return "Green"
        return "Orange"

    summary["alert"] = summary.apply(alert_status, axis=1)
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
                        if records:
                            st.success(
                                result.get("display_answer")
                                or f"Found {len(records)} matching student record(s)."
                            )
                            records_df = pd.DataFrame(records).rename(
                                columns={
                                    "student_id": "Student ID",
                                    "student_name": "Student Name",
                                    "weighted_attendance_pct": "Weighted Attendance %",
                                    "grade": "Grade",
                                    "current_module": "Current Module",
                                    "mentor_id": "Mentor ID",
                                    "batch": "Batch",
                                    "course_name": "Course",
                                    "alert": "Alert",
                                }
                            )
                            st.dataframe(
                                records_df,
                                column_config={
                                    "Weighted Attendance %": st.column_config.NumberColumn(
                                        "Weighted Attendance %",
                                        format="%.2f%%",
                                    ),
                                    "Grade": st.column_config.NumberColumn(
                                        "Grade",
                                        format="%.2f",
                                    ),
                                },
                                hide_index=True,
                                alt="Student records matching the AI assistant query",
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
                                "Check the Gemini configuration in .env."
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
