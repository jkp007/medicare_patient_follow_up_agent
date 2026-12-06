from pathlib import Path
import pandas as pd


def load_data(filepath: str = "patient_data.csv") -> pd.DataFrame:
    """Load patient CSV and normalize column headers to snake_case."""
    if not Path(filepath).is_file():
        raise FileNotFoundError(f"Patient data file not found: {filepath}")
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    return df


def get_eda_summary(df: pd.DataFrame) -> dict:
    """Return a JSON-serializable EDA summary with native Python types."""
    missed = df.get("missed_last_appointment", pd.Series(dtype=str))
    missed_count = int(missed.fillna("").astype(str).str.strip().str.lower().eq("yes").sum())
    diagnoses = df.get("diagnosis", pd.Series(dtype=str)).value_counts()
    return {
        "total_patients": int(len(df)),
        "missed_appointment_count": missed_count,
        "diagnosis_distribution": {str(k): int(v) for k, v in diagnoses.items()},
        "missing_values": {str(k): int(v) for k, v in df.isna().sum().items()},
    }
