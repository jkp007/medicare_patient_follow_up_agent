import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import get_eda_summary, load_data


EXPECTED_COLUMNS = {
    "patient_id",
    "patient_name",
    "age",
    "gender",
    "diagnosis",
    "current_medication",
    "lab_test",
    "lab_value",
    "lab_unit",
    "last_visit_date",
    "next_scheduled_visit",
    "days_since_last_visit",
    "missed_last_appointment",
    "vitals_bp_systolic",
    "vitals_bp_diastolic",
    "vitals_heart_rate",
    "vitals_spo2",
    "notes",
}


def test_load_patient_data_returns_dataframe() -> None:
    df = load_data("patient_data.csv")
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 100
    assert len(df.columns) == 18


def test_column_normalization(tmp_path: Path) -> None:
    df = load_data("patient_data.csv")
    assert EXPECTED_COLUMNS.issubset(set(df.columns))
    for col in df.columns:
        assert col == col.strip().lower().replace(" ", "_")

    dirty_csv = tmp_path / "dirty_headers.csv"
    dirty_csv.write_text(
        " Patient ID ,Lab Value,Next Scheduled Visit , Vitals Heart Rate\n"
        "P0001,9.9,2024-06-08,95\n",
        encoding="utf-8",
    )
    dirty_df = load_data(str(dirty_csv))
    assert list(dirty_df.columns) == [
        "patient_id",
        "lab_value",
        "next_scheduled_visit",
        "vitals_heart_rate",
    ]


def test_missing_file_raises_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        load_data(str(missing_path))


def test_eda_summary_structure() -> None:
    df = load_data("patient_data.csv")
    summary = get_eda_summary(df)

    assert isinstance(summary, dict)
    for key in (
        "total_patients",
        "missed_appointment_count",
        "diagnosis_distribution",
        "missing_values",
    ):
        assert key in summary

    assert type(summary["total_patients"]) is int
    assert summary["total_patients"] == 100
    assert type(summary["missed_appointment_count"]) is int
    assert summary["missed_appointment_count"] == 15

    assert isinstance(summary["diagnosis_distribution"], dict)
    assert sum(summary["diagnosis_distribution"].values()) == 100
    assert all(
        type(k) is str and type(v) is int
        for k, v in summary["diagnosis_distribution"].items()
    )

    assert isinstance(summary["missing_values"], dict)
    assert set(summary["missing_values"].keys()) == set(df.columns)
    assert all(
        type(k) is str and type(v) is int
        for k, v in summary["missing_values"].items()
    )

    serialized = json.dumps(summary)
    assert isinstance(serialized, str)
