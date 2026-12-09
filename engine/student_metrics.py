"""Shared deterministic calculations for student academic metrics."""

from __future__ import annotations

import pandas as pd


GRADE_COMPONENTS = ("quiz", "assignment", "project", "exam")
GRADE_WEIGHTS = {"quiz": 0.20, "assignment": 0.30, "project": 0.25, "exam": 0.25}
SESSION_WEIGHTS = {"lab": 1.5, "lecture": 1.0, "mentoring": 1.0}
ALERT_LABELS = {1: "Red", 2: "Yellow", 3: "Orange", 4: "Green"}
ALERT_THRESHOLDS = {
    "red_grade_below": 50,
    "red_attendance_below": 60,
    "yellow_grade_below": 65,
    "yellow_attendance_below": 70,
    "green_grade_at_least": 75,
    "green_attendance_at_least": 75,
}


def classify_alert(grade: float, weighted_attendance: float) -> int:
    """Classify a student's alert, honoring the documented priority order."""
    if (
        grade < ALERT_THRESHOLDS["red_grade_below"]
        or weighted_attendance < ALERT_THRESHOLDS["red_attendance_below"]
    ):
        return 1
    if (
        grade < ALERT_THRESHOLDS["yellow_grade_below"]
        or weighted_attendance < ALERT_THRESHOLDS["yellow_attendance_below"]
    ):
        return 2
    if (
        grade >= ALERT_THRESHOLDS["green_grade_at_least"]
        and weighted_attendance >= ALERT_THRESHOLDS["green_attendance_at_least"]
    ):
        return 4
    return 3


def calculate_student_metrics(
    students: pd.DataFrame,
    assessments: pd.DataFrame,
    attendance: pd.DataFrame,
) -> pd.DataFrame:
    """Return grades, weighted attendance, and alert codes indexed by student ID."""
    student_ids = pd.Index(students["student_id"], name="student_id")

    assessment_totals = (
        assessments.groupby(["student_id", "type"], as_index=False)
        .agg(scored=("scored", "sum"), max_score=("max_score", "sum"))
    )
    assessment_totals["component_average"] = (
        assessment_totals["scored"]
        / assessment_totals["max_score"].replace(0, pd.NA)
    ).fillna(0) * 100
    grade_table = (
        assessment_totals.pivot(
            index="student_id", columns="type", values="component_average"
        )
        .reindex(columns=GRADE_COMPONENTS)
        .fillna(0)
        .reindex(student_ids, fill_value=0)
    )
    metrics = grade_table.rename(columns=lambda component: f"{component}_avg")
    metrics["grade"] = sum(
        metrics[f"{component}_avg"] * weight
        for component, weight in GRADE_WEIGHTS.items()
    )

    att = attendance.copy()
    if "date" in att.columns:
        att["date"] = pd.to_datetime(att["date"])
    att["weight"] = att["session_type"].map(SESSION_WEIGHTS).fillna(1.0)
    att["credit"] = (
        att["status"].map({"present": 1.0, "late": 0.5, "absent": 0.0}).fillna(0.0)
    )
    att["weighted_num"] = att["weight"] * att["credit"]
    attendance_metrics = att.groupby("student_id").agg(
        weighted_num=("weighted_num", "sum"),
        weighted_den=("weight", "sum"),
        simple_att=("credit", "mean"),
        attendance_count=("status", "size"),
    )
    attendance_metrics["weighted_att"] = (
        100
        * attendance_metrics["weighted_num"]
        / attendance_metrics["weighted_den"].replace(0, pd.NA)
    ).fillna(0)
    for session_type in SESSION_WEIGHTS:
        by_session = att[att["session_type"].eq(session_type)].groupby("student_id")[
            "credit"
        ].mean()
        attendance_metrics[f"{session_type}_att"] = by_session * 100

    def max_consecutive_absent(group: pd.DataFrame) -> int:
        current = maximum = 0
        for status in group.sort_values("date")["status"]:
            if status == "absent":
                current += 1
                maximum = max(maximum, current)
            else:
                current = 0
        return maximum

    if "date" in att.columns:
        attendance_metrics["max_consecutive_absent"] = (
            att.groupby("student_id").apply(max_consecutive_absent)
        )
    else:
        attendance_metrics["max_consecutive_absent"] = 0

    metrics = metrics.join(attendance_metrics).reindex(student_ids)
    metrics["weighted_att"] = metrics["weighted_att"].fillna(0.0)
    metrics["simple_att"] = metrics["simple_att"].fillna(0.0) * 100
    fill_columns = [
        "weighted_num",
        "weighted_den",
        "attendance_count",
        "lecture_att",
        "lab_att",
        "mentoring_att",
        "max_consecutive_absent",
    ]
    metrics[fill_columns] = metrics[fill_columns].fillna(0)

    metrics["alert"] = [
        classify_alert(grade, attendance)
        for grade, attendance in zip(
            metrics["grade"], metrics["weighted_att"], strict=True
        )
    ]
    return metrics
