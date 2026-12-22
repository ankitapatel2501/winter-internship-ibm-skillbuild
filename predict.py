"""Inference script for the trained PyTorch HeartDiseaseMLP model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import torch

from data_pipeline import RAW_FEATURE_COLUMNS, sanitize_feature_placeholders
from model import HeartDiseaseMLP


def load_model_bundle(artifacts_dir: Path) -> tuple[HeartDiseaseMLP, Any]:
    """Load the fitted scikit-learn preprocessor and PyTorch MLP checkpoint."""
    preprocessor_path = artifacts_dir / "preprocessor.joblib"
    checkpoint_path = artifacts_dir / "heart_disease_mlp.pt"
    if not preprocessor_path.exists() or not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model artifacts not found in {artifacts_dir}. Run `train.py` first."
        )

    preprocessor = joblib.load(preprocessor_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    model = HeartDiseaseMLP(
        input_dim=checkpoint["input_dim"],
        hidden_dims=checkpoint["hidden_dims"],
        dropout_rates=checkpoint["dropout_rates"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, preprocessor


def predict_dataframe(
    df_input: pd.DataFrame,
    model: HeartDiseaseMLP,
    preprocessor: Any,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Validate raw patient feature columns, preprocess, and return predictions."""
    df = df_input.copy()
    unnamed_cols = [c for c in df.columns if c.startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    missing_cols = set(RAW_FEATURE_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Input is missing required feature columns: {sorted(missing_cols)}")

    sanitized = sanitize_feature_placeholders(df[RAW_FEATURE_COLUMNS])
    X_processed = preprocessor.transform(sanitized).astype(np.float32)
    tensor_x = torch.tensor(X_processed, dtype=torch.float32)
    with torch.inference_mode():
        probs = model.predict_proba(tensor_x).numpy()

    preds = (probs >= threshold).astype(int)
    results = df.copy()
    results["disease_probability"] = np.round(probs, 4)
    results["predicted_target"] = preds
    results["predicted_label"] = np.where(preds == 1, "Heart Disease", "No Heart Disease")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with the trained HeartDiseaseMLP model")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"), help="Directory with saved artifacts")
    parser.add_argument("--csv", type=Path, help="Path to CSV file of patient features")
    parser.add_argument("--json", type=str, help="JSON string for a single patient or list of patients")
    parser.add_argument("--demo", action="store_true", help="Run prediction on two sample patient records")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold")
    args = parser.parse_args()

    model, preprocessor = load_model_bundle(args.artifacts_dir)

    if args.csv:
        input_df = pd.read_csv(args.csv)
    elif args.json:
        parsed = json.loads(args.json)
        records: List[Dict[str, Any]] = parsed if isinstance(parsed, list) else [parsed]
        input_df = pd.DataFrame(records)
    elif args.demo:
        input_df = pd.DataFrame(
            [
                {
                    "age": 63,
                    "sex": 1,
                    "cp": 3,
                    "trestbps": 145,
                    "chol": 233,
                    "fbs": 1,
                    "restecg": 0,
                    "thalach": 150,
                    "exang": 0,
                    "oldpeak": 2.3,
                    "slope": 0,
                    "ca": 0,
                    "thal": 1,
                },
                {
                    "age": 67,
                    "sex": 1,
                    "cp": 0,
                    "trestbps": 160,
                    "chol": 286,
                    "fbs": 0,
                    "restecg": 0,
                    "thalach": 108,
                    "exang": 1,
                    "oldpeak": 1.5,
                    "slope": 1,
                    "ca": 3,
                    "thal": 2,
                },
            ]
        )
    else:
        parser.error("Provide one of --csv, --json, or --demo.")
        return

    predictions = predict_dataframe(input_df, model, preprocessor, threshold=args.threshold)
    output_cols = ["age", "sex", "cp", "thalach", "oldpeak", "ca", "thal", "disease_probability", "predicted_target", "predicted_label"]
    print(predictions[output_cols].to_string(index=False))


if __name__ == "__main__":
    main()
