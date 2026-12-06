import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from google.genai import types

from src.tools import (
    TOOLS_SCHEMA,
    build_tool_registry,
    get_missed_appointment_patients,
    get_patient_record,
    search_patients_by_diagnosis,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "patient_data.csv"


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "patient_id": "P0001",
                "patient_name": "Aarav Sharma",
                "age": np.int64(68),
                "gender": "Male",
                "diagnosis": "Type 2 Diabetes",
                "current_medication": "Metformin 500mg",
                "lab_test": "HbA1c",
                "lab_value": np.float64(9.9),
                "lab_unit": "%",
                "last_visit_date": "2024-04-24",
                "next_scheduled_visit": "2024-06-08",
                "days_since_last_visit": np.int64(251),
                "missed_last_appointment": "No",
                "vitals_bp_systolic": np.int64(174),
                "vitals_bp_diastolic": np.int64(70),
                "vitals_heart_rate": np.int64(95),
                "vitals_spo2": np.int64(96),
                "notes": "Patient reports good medication adherence.",
            },
            {
                "patient_id": "P0018",
                "patient_name": "Lakshmi Menon",
                "age": np.int64(36),
                "gender": "Female",
                "diagnosis": "Heart Failure",
                "current_medication": "Furosemide 40mg",
                "lab_test": "BNP",
                "lab_value": np.float64(952.3),
                "lab_unit": "pg/mL",
                "last_visit_date": "2024-07-27",
                "next_scheduled_visit": "2024-09-10",
                "days_since_last_visit": np.int64(157),
                "missed_last_appointment": "Yes",
                "vitals_bp_systolic": np.int64(160),
                "vitals_bp_diastolic": np.int64(87),
                "vitals_heart_rate": np.int64(85),
                "vitals_spo2": np.int64(92),
                "notes": np.nan,
            },
            {
                "patient_id": "P0066",
                "patient_name": "Angela Pereira",
                "age": np.int64(70),
                "gender": "Male",
                "diagnosis": "Type 2 Diabetes, CKD",
                "current_medication": "Insulin Glargine 10U, Losartan 50mg",
                "lab_test": "HbA1c",
                "lab_value": np.float64(10.1),
                "lab_unit": "%",
                "last_visit_date": "2024-02-13",
                "next_scheduled_visit": "2024-03-29",
                "days_since_last_visit": np.int64(322),
                "missed_last_appointment": "yes",
                "vitals_bp_systolic": np.int64(158),
                "vitals_bp_diastolic": np.int64(103),
                "vitals_heart_rate": np.int64(96),
                "vitals_spo2": np.int64(99),
                "notes": "Referred to specialist for further evaluation.",
            },
        ]
    )


def _assert_json_native(obj) -> None:
    json.dumps(obj, allow_nan=False)
    items = [obj] if isinstance(obj, dict) else obj
    for row in items:
        for val in row.values():
            assert not isinstance(val, (np.generic,))


def test_get_patient_by_id_found(sample_df: pd.DataFrame) -> None:
    record = get_patient_record(sample_df, "P0001")
    assert record["patient_id"] == "P0001"
    assert record["patient_name"] == "Aarav Sharma"
    assert record["age"] == 68
    assert isinstance(record["age"], int)
    assert isinstance(record["lab_value"], float)
    _assert_json_native(record)

    trimmed = get_patient_record(sample_df, " p0018 ")
    assert trimmed["patient_id"] == "P0018"
    assert trimmed["notes"] is None
    _assert_json_native(trimmed)


def test_get_patient_by_id_not_found(sample_df: pd.DataFrame) -> None:
    result = get_patient_record(sample_df, "P9999")
    assert result == {"error": "Patient P9999 not found"}
    _assert_json_native(result)


def test_get_missed_appointments(sample_df: pd.DataFrame) -> None:
    missed_desc = get_missed_appointment_patients(sample_df)
    assert [r["patient_id"] for r in missed_desc] == ["P0066", "P0018"]
    _assert_json_native(missed_desc)

    missed_asc = get_missed_appointment_patients(sample_df, descending=False, limit=1)
    assert [r["patient_id"] for r in missed_asc] == ["P0018"]

    # Gracefully handles unknown sort column without crashing
    missed_unknown_sort = get_missed_appointment_patients(sample_df, sort_by="nonexistent")
    assert len(missed_unknown_sort) == 2

    # Verify against real dataset (15 missed appointments in patient_data.csv)
    real_df = pd.read_csv(DATA_PATH)
    real_missed = get_missed_appointment_patients(real_df)
    assert len(real_missed) == 15
    assert all(r["missed_last_appointment"] == "Yes" for r in real_missed)
    days = [r["days_since_last_visit"] for r in real_missed]
    assert days == sorted(days, reverse=True)
    _assert_json_native(real_missed)


def test_filter_patients_by_condition(sample_df: pd.DataFrame) -> None:
    diabetes = search_patients_by_diagnosis(sample_df, diagnosis="diabetes")
    assert {r["patient_id"] for r in diabetes} == {"P0001", "P0066"}
    _assert_json_native(diabetes)

    high_hba1c_elderly = search_patients_by_diagnosis(
        sample_df,
        diagnosis="diabetes",
        lab_test="hba1c",
        min_lab_value=10.0,
        min_age=65,
    )
    assert [r["patient_id"] for r in high_hba1c_elderly] == ["P0066"]

    hypoxic_hf = search_patients_by_diagnosis(
        sample_df,
        max_spo2=94,
        min_bp_systolic=150,
    )
    assert [r["patient_id"] for r in hypoxic_hf] == ["P0018"]

    bounded_lab = search_patients_by_diagnosis(
        sample_df,
        lab_test="HbA1c",
        max_lab_value=10.0,
    )
    assert [r["patient_id"] for r in bounded_lab] == ["P0001"]

    none_found = search_patients_by_diagnosis(sample_df, diagnosis="Asthma")
    assert none_found == []


def test_tool_schemas_valid(sample_df: pd.DataFrame) -> None:
    assert isinstance(TOOLS_SCHEMA, types.Tool)
    decls = TOOLS_SCHEMA.function_declarations
    assert decls is not None and len(decls) == 3

    expected_names = {
        "get_patient_record",
        "get_missed_appointment_patients",
        "search_patients_by_diagnosis",
    }
    by_name = {d.name: d for d in decls}
    assert set(by_name) == expected_names

    for name, decl in by_name.items():
        assert isinstance(decl, types.FunctionDeclaration)
        assert decl.description and len(decl.description.strip()) > 10
        assert isinstance(decl.parameters, types.Schema)
        assert decl.parameters.type == types.Type.OBJECT
        assert decl.parameters.properties

    assert by_name["get_patient_record"].parameters.required == ["patient_id"]
    assert set(by_name["get_patient_record"].parameters.properties) == {"patient_id"}
    assert set(by_name["get_missed_appointment_patients"].parameters.properties) == {
        "sort_by",
        "descending",
        "limit",
    }
    assert set(by_name["search_patients_by_diagnosis"].parameters.properties) == {
        "diagnosis",
        "lab_test",
        "min_lab_value",
        "max_lab_value",
        "min_bp_systolic",
        "max_spo2",
        "min_age",
    }

    # Verify compatibility with GenerateContentConfig
    config = types.GenerateContentConfig(tools=[TOOLS_SCHEMA])
    assert config.tools == [TOOLS_SCHEMA]


def test_build_tool_registry(sample_df: pd.DataFrame) -> None:
    registry = build_tool_registry(sample_df)
    assert set(registry) == {
        "get_patient_record",
        "get_missed_appointment_patients",
        "search_patients_by_diagnosis",
    }
    assert all(callable(fn) for fn in registry.values())
    assert registry["get_patient_record"](patient_id="P0001")["patient_id"] == "P0001"
    assert len(registry["get_missed_appointment_patients"](limit=1)) == 1
    assert len(registry["search_patients_by_diagnosis"](diagnosis="Heart Failure")) == 1
