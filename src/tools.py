from collections.abc import Callable
from functools import partial

import pandas as pd
from google.genai import types


def _native(v):
    # Convert pandas NA/NaN to None and unwrap NumPy scalars (.item()) into JSON-safe Python primitives.
    return None if (pd.api.types.is_scalar(v) and pd.isna(v)) else (v.item() if hasattr(v, "item") else v)


def _df_to_records(frame: pd.DataFrame) -> list[dict]:
    """Convert DataFrame rows into JSON-serializable dicts with native Python values."""
    return [{k: _native(v) for k, v in row.items()} for row in frame.to_dict(orient="records")]


def get_patient_record(df: pd.DataFrame, patient_id: str) -> dict:
    """Return a patient's clinical record by case-insensitive ID, or an error dict."""
    target = str(patient_id).strip().casefold()
    match = df[df["patient_id"].astype(str).str.strip().str.casefold() == target]
    # Return a structured error dict instead of raising so the LLM can observe the miss and recover.
    return {"error": f"Patient {patient_id} not found"} if match.empty else _df_to_records(match.iloc[:1])[0]


def get_missed_appointment_patients(
    df: pd.DataFrame, sort_by: str = "days_since_last_visit", descending: bool = True, limit: int | None = None
) -> list[dict]:
    """Return patients who missed their last appointment, optionally sorted and limited."""
    subset = df[df["missed_last_appointment"].astype(str).str.strip().str.casefold() == "yes"]
    if sort_by and sort_by in subset.columns:
        # Push missing sort values to the end regardless of sort direction.
        subset = subset.sort_values(by=sort_by, ascending=not descending, na_position="last")
    if limit is not None:
        subset = subset.head(max(0, int(limit)))
    return _df_to_records(subset)


def search_patients_by_diagnosis(
    df: pd.DataFrame, diagnosis: str = "", lab_test: str | None = None,
    min_lab_value: float | None = None, max_lab_value: float | None = None,
    min_bp_systolic: int | None = None, max_spo2: int | None = None, min_age: int | None = None,
) -> list[dict]:
    """Filter patients dynamically by diagnosis substring and clinical metric thresholds."""
    # Accumulate a boolean mask across all active filters so criteria compose with AND semantics.
    mask = pd.Series(True, index=df.index)
    for col, needle in (("diagnosis", diagnosis), ("lab_test", lab_test)):
        if needle and str(needle).strip():
            # regex=False treats the query as a literal substring, preventing regex syntax errors.
            mask &= df[col].astype(str).str.contains(str(needle).strip(), case=False, na=False, regex=False)
    for col, val, is_min in (
        ("lab_value", min_lab_value, True), ("lab_value", max_lab_value, False),
        ("vitals_bp_systolic", min_bp_systolic, True), ("vitals_spo2", max_spo2, False), ("age", min_age, True),
    ):
        if val is not None:
            mask &= df[col] >= val if is_min else df[col] <= val
    # Treat NA comparisons as False so rows with missing metrics are excluded cleanly.
    return _df_to_records(df[mask.fillna(False)])


def build_tool_registry(df: pd.DataFrame) -> dict[str, Callable]:
    """Bind DataFrame-backed clinical tools into a name-to-callable registry."""
    # Pre-bind df via partial so the agent loop only passes LLM-supplied arguments; keys match TOOLS_SCHEMA names.
    return {fn.__name__: partial(fn, df) for fn in (get_patient_record, get_missed_appointment_patients, search_patients_by_diagnosis)}


_T = types.Type


def _decl(name: str, desc: str, props: dict[str, tuple[types.Type, str]], required: list[str] | None = None) -> types.FunctionDeclaration:
    # Build a Gemini FunctionDeclaration whose parameter keys match the bound Python function's kwargs.
    schema = types.Schema(type=_T.OBJECT, properties={k: types.Schema(type=t, description=d) for k, (t, d) in props.items()}, required=required)
    return types.FunctionDeclaration(name=name, description=desc, parameters=schema)


# Model-facing tool declarations; names and parameter keys must stay aligned with build_tool_registry.
TOOLS_SCHEMA = types.Tool(function_declarations=[
    _decl("get_patient_record", "Retrieve the complete clinical record for a single patient by patient_id.",
          {"patient_id": (_T.STRING, "Unique patient ID, e.g. 'P0001'.")}, required=["patient_id"]),
    _decl("get_missed_appointment_patients", "List all patients who missed their last scheduled appointment, returning each patient's complete clinical record.",
          {"sort_by": (_T.STRING, "Column name to sort by (default 'days_since_last_visit')."),
           "descending": (_T.BOOLEAN, "Sort descending when true (default true)."),
           "limit": (_T.INTEGER, "Optional maximum number of records to return.")}),
    _decl("search_patients_by_diagnosis", "Search patients by diagnosis substring and/or clinical metric thresholds, returning each matching patient's complete clinical record.",
          {"diagnosis": (_T.STRING, "Case-insensitive diagnosis substring (e.g. 'Diabetes')."),
           "lab_test": (_T.STRING, "Lab test name filter (e.g. 'HbA1c', 'BNP', 'eGFR')."),
           "min_lab_value": (_T.NUMBER, "Minimum lab_value threshold."),
           "max_lab_value": (_T.NUMBER, "Maximum lab_value threshold."),
           "min_bp_systolic": (_T.INTEGER, "Minimum vitals_bp_systolic (mmHg) threshold."),
           "max_spo2": (_T.INTEGER, "Maximum vitals_spo2 (%) threshold."),
           "min_age": (_T.INTEGER, "Minimum patient age in years.")}),
])
