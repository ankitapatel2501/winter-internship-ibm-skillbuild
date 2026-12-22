"""Data loading, auditing, splitting, and leakage-free preprocessing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "target"

# Numeric features standardized to zero mean and unit variance.
NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
# Already binary (0/1) clinical indicators plus deterministic missingness flags.
BINARY_COLS = ["sex", "fbs", "exang", "ca_is_missing", "thal_is_missing"]
# Nominal categorical features (integer-coded in CSV; thal=0 indicates missing).
CATEGORICAL_COLS = ["cp", "restecg", "slope", "thal"]

RAW_FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
FEATURE_COLUMNS = RAW_FEATURE_COLUMNS + ["ca_is_missing", "thal_is_missing"]

FEATURE_DESCRIPTIONS = {
    "age": "Age in years",
    "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (0-3 nominal)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)",
    "restecg": "Resting ECG results (0-2 nominal)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (1 = yes, 0 = no)",
    "oldpeak": "ST depression induced by exercise relative to rest",
    "slope": "Slope of peak exercise ST segment (0-2)",
    "ca": "Number of major vessels colored by fluoroscopy (0-3; 4 = missing)",
    "thal": "Thalassemia status (1-3 nominal; 0 = missing)",
}


@dataclass(frozen=True)
class DatasetSplits:
    """Container holding stratified train, validation, and test DataFrames."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    X_dev: pd.DataFrame
    y_dev: np.ndarray
    raw_rows: int
    duplicates_removed: int


def load_and_clean_dataset(csv_path: str | Path) -> Tuple[pd.DataFrame, int, int]:
    """Load heart_disease.csv, drop unnamed index column, and remove duplicates.

    Also maps UCI/Kaggle anomalous integer placeholders (`ca == 4`, `thal == 0`)
    to `np.nan` so imputation is learned strictly from training splits.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    unnamed_cols = [c for c in df.columns if c.startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    expected_cols = set(RAW_FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing_cols)}")

    raw_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = raw_rows - len(df)

    # Drop rows without valid binary target if any ever occur in future files.
    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    df = sanitize_feature_placeholders(df)
    return df, raw_rows, duplicates_removed


def sanitize_feature_placeholders(df: pd.DataFrame) -> pd.DataFrame:
    """Convert known encoded missing-value placeholders to NaN and record flags."""
    cleaned = df.copy()
    cleaned["ca_is_missing"] = (
        (cleaned["ca"] == 4) | cleaned["ca"].isna()
    ).astype(int)
    cleaned["thal_is_missing"] = (
        (cleaned["thal"] == 0) | cleaned["thal"].isna()
    ).astype(int)
    cleaned.loc[cleaned["ca"] == 4, "ca"] = np.nan
    cleaned.loc[cleaned["thal"] == 0, "thal"] = np.nan
    return cleaned


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for tabular DL preprocessing.

    Returns dense float32-compatible arrays ready for PyTorch tensors.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLS),
            ("bin", binary_pipeline, BINARY_COLS),
            ("cat", categorical_pipeline, CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def create_stratified_splits(
    df: pd.DataFrame,
    raw_rows: int,
    duplicates_removed: int,
    test_size: float = 0.20,
    val_size_of_dev: float = 0.25,
    random_state: int = 42,
) -> DatasetSplits:
    """Split dataset into stratified train (60%), val (20%), and test (20%) sets."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=val_size_of_dev,
        stratify=y_dev,
        random_state=random_state,
    )

    return DatasetSplits(
        X_train=X_train.reset_index(drop=True),
        y_train=y_train,
        X_val=X_val.reset_index(drop=True),
        y_val=y_val,
        X_test=X_test.reset_index(drop=True),
        y_test=y_test,
        X_dev=X_dev.reset_index(drop=True),
        y_dev=y_dev,
        raw_rows=raw_rows,
        duplicates_removed=duplicates_removed,
    )
