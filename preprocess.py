"""Reproducible cleaning and feature engineering for UCI Adult Income."""
from pathlib import Path
import json
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
ZIP_PATH = RAW_DIR / "adult.zip"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]
NUMERIC = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = [c for c in COLUMNS if c not in NUMERIC and c != "income"]


def read_source() -> pd.DataFrame:
    """Read the official UCI train and test files from the downloaded archive."""
    with zipfile.ZipFile(ZIP_PATH) as archive:
        train = pd.read_csv(archive.open("adult.data"), header=None, names=COLUMNS,
                            skipinitialspace=True, na_values="?")
        test = pd.read_csv(archive.open("adult.test"), header=None, names=COLUMNS,
                           skiprows=1, skipinitialspace=True, na_values="?")
    data = pd.concat([train, test], ignore_index=True)
    for col in data.select_dtypes(include="object"):
        data[col] = data[col].str.strip()
    data["income"] = data["income"].str.rstrip(".")
    return data


def preprocess(data: pd.DataFrame):
    before = len(data)
    missing_before = int(data.isna().sum().sum())
    duplicates = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()
    for col in NUMERIC:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data[col] = data[col].fillna(data[col].median())
    for col in CATEGORICAL + ["income"]:
        data[col] = data[col].fillna(data[col].mode(dropna=True).iloc[0])

    # Derived features that summarize wealth signals, age, and weekly work hours.
    data["capital_net"] = data["capital_gain"] - data["capital_loss"]
    data["has_capital_gain"] = (data["capital_gain"] > 0).astype("int8")
    data["age_group"] = pd.cut(data["age"], bins=[0, 25, 35, 45, 55, 65, float("inf")],
                               labels=["18-25", "26-35", "36-45", "46-55", "56-65", "66+"])
    data["hours_category"] = pd.cut(data["hours_per_week"], bins=[0, 20, 40, 60, float("inf")],
                                    labels=["part_time", "standard", "long", "very_long"],
                                    include_lowest=True)

    # Preserve valid extreme values; flag IQR outliers for review instead of deleting records.
    outlier_counts = {}
    for col in NUMERIC:
        q1, q3 = data[col].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        outlier_counts[col] = int(((data[col] < low) | (data[col] > high)).sum())
    data = data.dropna(subset=["age_group", "hours_category"]).copy()
    report = {
        "source_records": before,
        "exact_duplicates_removed": duplicates,
        "missing_cells_before_imputation": missing_before,
        "cleaned_records": len(data),
        "cleaned_columns": len(data.columns),
        "missing_cells_after_cleaning": int(data.isna().sum().sum()),
        "income_counts": {str(k): int(v) for k, v in data["income"].value_counts().items()},
        "iqr_outlier_counts_flagged_not_removed": outlier_counts,
        "engineered_features": ["capital_net", "has_capital_gain", "age_group", "hours_category"],
        "missing_value_policy": "Numeric columns: median imputation; categorical columns: mode imputation.",
        "outlier_policy": "IQR outliers are counted for review, not removed because extreme values can be valid.",
    }
    return data, report


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    raw = read_source()
    clean, report = preprocess(raw)
    clean.to_csv(OUT_DIR / "adult_income_clean.csv", index=False)
    (REPORT_DIR / "processing_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = ["UCI Adult Income preprocessing completed", ""]
    summary.extend(f"{key}: {value}" for key, value in report.items())
    (REPORT_DIR / "run_output.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
