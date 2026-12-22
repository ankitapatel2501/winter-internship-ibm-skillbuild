"""Training, cross-validation, baseline comparison, and evaluation script."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, Tuple

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "matplotlib_cache")

import joblib
import matplotlib
import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader

from data_pipeline import (
    FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    build_preprocessor,
    create_stratified_splits,
    load_and_clean_dataset,
)
from model import HeartDiseaseMLP, TabularDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# NumPy 2.x + macOS Accelerate can emit spurious FP flags in sklearn linear matmul.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select CUDA if available, otherwise CPU (MPS disabled where unsupported)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute binary classification metrics from true labels and predicted probabilities."""
    y_pred = (y_prob >= threshold).astype(int)
    clipped_prob = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, clipped_prob, labels=[0, 1])),
    }


def predict_pytorch_probs(
    model: HeartDiseaseMLP,
    X_array: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Run batched/tensor inference with a PyTorch MLP and return 1D probabilities."""
    model.eval()
    tensor_x = torch.tensor(X_array, dtype=torch.float32, device=device)
    with torch.inference_mode():
        probs = model.predict_proba(tensor_x).cpu().numpy()
    return probs


def train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden_dims: Tuple[int, ...] = (64, 32),
    dropout_rates: Tuple[float, ...] = (0.30, 0.25),
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 32,
    max_epochs: int = 200,
    patience: int = 25,
    seed: int = 42,
    device: torch.device | None = None,
) -> Tuple[HeartDiseaseMLP, Dict[str, list[float]], int]:
    """Train HeartDiseaseMLP with AdamW, LR scheduling, and early stopping on val_loss."""
    set_seed(seed)
    device = device or get_device()

    train_dataset = TabularDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = HeartDiseaseMLP(
        input_dim=X_train.shape[1],
        hidden_dims=hidden_dims,
        dropout_rates=dropout_rates,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=8,
        min_lr=1e-5,
    )

    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device).unsqueeze(1)

    history: Dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "train_auc": [],
        "val_auc": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            train_logits = model(X_train_t)
            val_logits = model(X_val_t)

            train_loss = float(criterion(train_logits, y_train_t).item())
            val_loss = float(criterion(val_logits, y_val_t).item())

            train_probs = torch.sigmoid(train_logits).squeeze(-1).cpu().numpy()
            val_probs = torch.sigmoid(val_logits).squeeze(-1).cpu().numpy()

        train_metrics = compute_metrics(y_train, train_probs)
        val_metrics = compute_metrics(y_val, val_probs)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["train_auc"].append(train_metrics["roc_auc"])
        history["val_auc"].append(val_metrics["roc_auc"])
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    model.load_state_dict(best_state)
    return model, history, best_epoch


def run_cross_validation(
    X_dev,
    y_dev: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
    device: torch.device | None = None,
) -> Dict[str, Dict[str, float]]:
    """Run Stratified K-Fold CV on the development set without touching test data."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    mlp_fold_metrics = []
    lr_fold_metrics = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_dev, y_dev), start=1):
        X_tr = X_dev.iloc[tr_idx]
        y_tr = y_dev[tr_idx]
        X_va = X_dev.iloc[va_idx]
        y_va = y_dev[va_idx]

        # Fit preprocessing strictly inside each training fold.
        prep = build_preprocessor()
        X_tr_arr = prep.fit_transform(X_tr).astype(np.float32)
        X_va_arr = prep.transform(X_va).astype(np.float32)

        mlp_model, _, _ = train_pytorch_mlp(
            X_tr_arr,
            y_tr,
            X_va_arr,
            y_va,
            seed=seed + fold_idx,
            device=device,
        )
        mlp_probs = predict_pytorch_probs(mlp_model, X_va_arr, device or get_device())
        mlp_fold_metrics.append(compute_metrics(y_va, mlp_probs))

        lr_model = LogisticRegression(max_iter=1000, random_state=seed)
        lr_model.fit(X_tr_arr, y_tr)
        lr_probs = lr_model.predict_proba(X_va_arr)[:, 1]
        lr_fold_metrics.append(compute_metrics(y_va, lr_probs))

    def summarize(fold_list: list[Dict[str, float]]) -> Dict[str, float]:
        keys = fold_list[0].keys()
        summary: Dict[str, float] = {}
        for k in keys:
            vals = [m[k] for m in fold_list]
            summary[f"{k}_mean"] = float(np.mean(vals))
            summary[f"{k}_std"] = float(np.std(vals))
        return summary

    return {
        "pytorch_mlp_cv": summarize(mlp_fold_metrics),
        "logistic_regression_cv": summarize(lr_fold_metrics),
    }


def save_training_curves(
    history: Dict[str, list[float]],
    best_epoch: int,
    output_path: Path,
) -> None:
    """Plot training vs validation loss, accuracy, and ROC-AUC across epochs."""
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#1f77b4", lw=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="#d62728", lw=2)
    axes[0].axvline(best_epoch, color="#2ca02c", ls="--", lw=1.5, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title("BCE Loss Over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history["train_acc"], label="Train Acc", color="#1f77b4", lw=2)
    axes[1].plot(epochs, history["val_acc"], label="Val Acc", color="#ff7f0e", lw=2)
    axes[1].axvline(best_epoch, color="#2ca02c", ls="--", lw=1.5, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title("Accuracy Over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.45, 1.02)
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    axes[2].plot(epochs, history["train_auc"], label="Train ROC-AUC", color="#1f77b4", lw=2)
    axes[2].plot(epochs, history["val_auc"], label="Val ROC-AUC", color="#9467bd", lw=2)
    axes[2].axvline(best_epoch, color="#2ca02c", ls="--", lw=1.5, label=f"Best Epoch ({best_epoch})")
    axes[2].set_title("ROC-AUC Over Epochs")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("ROC-AUC")
    axes[2].set_ylim(0.50, 1.02)
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    fig.suptitle("PyTorch HeartDiseaseMLP Training Diagnostics", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_evaluation_plots(
    y_test: np.ndarray,
    mlp_test_probs: np.ndarray,
    lr_test_probs: np.ndarray,
    output_path: Path,
) -> None:
    """Plot held-out test Confusion Matrix, ROC curves, and Precision-Recall curves."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    mlp_preds = (mlp_test_probs >= 0.5).astype(int)
    cm = confusion_matrix(y_test, mlp_preds)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Disease (0)", "Heart Disease (1)"],
    )
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title("PyTorch MLP Test Confusion Matrix")

    mlp_fpr, mlp_tpr, _ = roc_curve(y_test, mlp_test_probs)
    lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_test_probs)
    mlp_auc = roc_auc_score(y_test, mlp_test_probs)
    lr_auc = roc_auc_score(y_test, lr_test_probs)

    axes[1].plot(mlp_fpr, mlp_tpr, color="#1f77b4", lw=2, label=f"PyTorch MLP (AUC = {mlp_auc:.2f})")
    axes[1].plot(lr_fpr, lr_tpr, color="#ff7f0e", lw=2, ls="--", label=f"Logistic Regression (AUC = {lr_auc:.2f})")
    axes[1].plot([0, 1], [0, 1], "k:", alpha=0.5, label="Chance")
    axes[1].set_title("Test ROC Curve Comparison")
    axes[1].set_xlabel("False Positive Rate (Positive label: 1)")
    axes[1].set_ylabel("True Positive Rate (Positive label: 1)")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.25)

    mlp_prec, mlp_rec, _ = precision_recall_curve(y_test, mlp_test_probs)
    lr_prec, lr_rec, _ = precision_recall_curve(y_test, lr_test_probs)
    mlp_ap = average_precision_score(y_test, mlp_test_probs)
    lr_ap = average_precision_score(y_test, lr_test_probs)

    axes[2].step(mlp_rec, mlp_prec, where="post", color="#1f77b4", lw=2, label=f"PyTorch MLP (AP = {mlp_ap:.2f})")
    axes[2].step(lr_rec, lr_prec, where="post", color="#ff7f0e", lw=2, ls="--", label=f"Logistic Regression (AP = {lr_ap:.2f})")
    axes[2].set_title("Test Precision-Recall Curve")
    axes[2].set_xlabel("Recall (Positive label: 1)")
    axes[2].set_ylabel("Precision (Positive label: 1)")
    axes[2].legend(loc="lower left")
    axes[2].grid(alpha=0.25)

    fig.suptitle("Held-Out Test Set Evaluation", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_training_pipeline(
    data_path: Path,
    artifacts_dir: Path,
    seed: int = 42,
    max_epochs: int = 200,
) -> Dict[str, Any]:
    """Execute end-to-end preprocessing, CV, DL training, baseline comparison, and artifact saving."""
    set_seed(seed)
    device = get_device()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df, raw_rows, duplicates_removed = load_and_clean_dataset(data_path)
    splits = create_stratified_splits(df, raw_rows, duplicates_removed, random_state=seed)

    # 1. Cross-validation on dev split (80%) for variance estimate.
    cv_summary = run_cross_validation(splits.X_dev, splits.y_dev, n_splits=5, seed=seed, device=device)

    # 2. Fit preprocessing strictly on X_train before transforming val and test.
    preprocessor = build_preprocessor()
    X_train_arr = preprocessor.fit_transform(splits.X_train).astype(np.float32)
    X_val_arr = preprocessor.transform(splits.X_val).astype(np.float32)
    X_test_arr = preprocessor.transform(splits.X_test).astype(np.float32)
    feature_names_out = list(preprocessor.get_feature_names_out())

    # 3. Train baselines on identical X_train split.
    dummy_clf = DummyClassifier(strategy="most_frequent")
    dummy_clf.fit(X_train_arr, splits.y_train)
    dummy_test_probs = dummy_clf.predict_proba(X_test_arr)[:, 1]

    lr_clf = LogisticRegression(max_iter=1000, random_state=seed)
    lr_clf.fit(X_train_arr, splits.y_train)
    lr_train_probs = lr_clf.predict_proba(X_train_arr)[:, 1]
    lr_val_probs = lr_clf.predict_proba(X_val_arr)[:, 1]
    lr_test_probs = lr_clf.predict_proba(X_test_arr)[:, 1]

    # 4. Train PyTorch MLP with validation early stopping.
    hidden_dims = (64, 32)
    dropout_rates = (0.30, 0.25)
    mlp_model, history, best_epoch = train_pytorch_mlp(
        X_train_arr,
        splits.y_train,
        X_val_arr,
        splits.y_val,
        hidden_dims=hidden_dims,
        dropout_rates=dropout_rates,
        max_epochs=max_epochs,
        seed=seed,
        device=device,
    )

    mlp_train_probs = predict_pytorch_probs(mlp_model, X_train_arr, device)
    mlp_val_probs = predict_pytorch_probs(mlp_model, X_val_arr, device)
    mlp_test_probs = predict_pytorch_probs(mlp_model, X_test_arr, device)

    mlp_test_preds = (mlp_test_probs >= 0.5).astype(int)
    test_cm = confusion_matrix(splits.y_test, mlp_test_preds).tolist()
    test_report = classification_report(
        splits.y_test,
        mlp_test_preds,
        target_names=["No Disease (0)", "Heart Disease (1)"],
        digits=4,
    )

    metrics_payload: Dict[str, Any] = {
        "dataset": {
            "path": str(data_path),
            "raw_rows": raw_rows,
            "duplicates_removed": duplicates_removed,
            "clean_rows": len(df),
            "train_rows": len(splits.X_train),
            "val_rows": len(splits.X_val),
            "test_rows": len(splits.X_test),
            "preprocessed_feature_dim": int(X_train_arr.shape[1]),
            "preprocessed_feature_names": feature_names_out,
        },
        "cross_validation_5fold_dev": cv_summary,
        "pytorch_mlp": {
            "best_epoch": best_epoch,
            "total_epochs_run": len(history["train_loss"]),
            "architecture": {
                "input_dim": int(X_train_arr.shape[1]),
                "hidden_dims": list(hidden_dims),
                "dropout_rates": list(dropout_rates),
            },
            "train": compute_metrics(splits.y_train, mlp_train_probs),
            "val": compute_metrics(splits.y_val, mlp_val_probs),
            "test": compute_metrics(splits.y_test, mlp_test_probs),
            "test_confusion_matrix": test_cm,
        },
        "baselines": {
            "majority_class_test": compute_metrics(splits.y_test, dummy_test_probs),
            "logistic_regression": {
                "train": compute_metrics(splits.y_train, lr_train_probs),
                "val": compute_metrics(splits.y_val, lr_val_probs),
                "test": compute_metrics(splits.y_test, lr_test_probs),
            },
        },
    }

    # 5. Persist model checkpoint, preprocessor, metrics, and diagnostic plots.
    preprocessor_path = artifacts_dir / "preprocessor.joblib"
    checkpoint_path = artifacts_dir / "heart_disease_mlp.pt"
    metrics_path = artifacts_dir / "metrics.json"
    curves_path = artifacts_dir / "training_curves.png"
    eval_plot_path = artifacts_dir / "evaluation_plots.png"

    joblib.dump(preprocessor, preprocessor_path)
    torch.save(
        {
            "model_state_dict": mlp_model.state_dict(),
            "input_dim": int(X_train_arr.shape[1]),
            "hidden_dims": list(hidden_dims),
            "dropout_rates": list(dropout_rates),
            "raw_feature_columns": RAW_FEATURE_COLUMNS,
            "model_feature_columns": FEATURE_COLUMNS,
            "preprocessed_feature_names": feature_names_out,
            "best_epoch": best_epoch,
            "test_metrics": metrics_payload["pytorch_mlp"]["test"],
        },
        checkpoint_path,
    )
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    save_training_curves(history, best_epoch, curves_path)
    save_evaluation_plots(splits.y_test, mlp_test_probs, lr_test_probs, eval_plot_path)

    print("=== Dataset Summary ===")
    print(
        f"Raw rows: {raw_rows} | Duplicates removed: {duplicates_removed} | "
        f"Clean rows: {len(df)} | Split (train/val/test): "
        f"{len(splits.X_train)}/{len(splits.X_val)}/{len(splits.X_test)}"
    )
    print(f"Preprocessed feature dimension: {X_train_arr.shape[1]}")

    print("\n=== 5-Fold Stratified CV on Dev Split (mean ± std) ===")
    mlp_cv = cv_summary["pytorch_mlp_cv"]
    lr_cv = cv_summary["logistic_regression_cv"]
    print(
        f"PyTorch MLP         | Acc: {mlp_cv['accuracy_mean']:.4f} ± {mlp_cv['accuracy_std']:.4f} "
        f"| F1: {mlp_cv['f1_mean']:.4f} ± {mlp_cv['f1_std']:.4f} "
        f"| ROC-AUC: {mlp_cv['roc_auc_mean']:.4f} ± {mlp_cv['roc_auc_std']:.4f}"
    )
    print(
        f"Logistic Regression | Acc: {lr_cv['accuracy_mean']:.4f} ± {lr_cv['accuracy_std']:.4f} "
        f"| F1: {lr_cv['f1_mean']:.4f} ± {lr_cv['f1_std']:.4f} "
        f"| ROC-AUC: {lr_cv['roc_auc_mean']:.4f} ± {lr_cv['roc_auc_std']:.4f}"
    )

    print(f"\n=== PyTorch MLP Split Diagnostics (Best Epoch: {best_epoch}) ===")
    for split_name in ("train", "val", "test"):
        m = metrics_payload["pytorch_mlp"][split_name]
        print(
            f"{split_name.upper():>5} | Acc: {m['accuracy']:.4f} | Prec: {m['precision']:.4f} "
            f"| Rec: {m['recall']:.4f} | F1: {m['f1']:.4f} "
            f"| ROC-AUC: {m['roc_auc']:.4f} | Loss: {m['log_loss']:.4f}"
        )

    print("\n=== Held-Out Test Comparison ===")
    maj_m = metrics_payload["baselines"]["majority_class_test"]
    lr_m = metrics_payload["baselines"]["logistic_regression"]["test"]
    mlp_m = metrics_payload["pytorch_mlp"]["test"]
    print(
        f"Majority Baseline   | Acc: {maj_m['accuracy']:.4f} | F1: {maj_m['f1']:.4f} | ROC-AUC: {maj_m['roc_auc']:.4f}"
    )
    print(
        f"Logistic Regression | Acc: {lr_m['accuracy']:.4f} | F1: {lr_m['f1']:.4f} | ROC-AUC: {lr_m['roc_auc']:.4f}"
    )
    print(
        f"PyTorch MLP (DL)    | Acc: {mlp_m['accuracy']:.4f} | F1: {mlp_m['f1']:.4f} | ROC-AUC: {mlp_m['roc_auc']:.4f}"
    )

    print("\n=== PyTorch MLP Test Classification Report ===")
    print(test_report)
    print("Confusion Matrix [rows=true 0/1, cols=pred 0/1]:", test_cm)
    print(f"\nSaved artifacts to: {artifacts_dir.resolve()}")

    return metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PyTorch DL classifier on heart_disease.csv")
    parser.add_argument("--data", type=Path, default=Path("heart_disease.csv"), help="Path to CSV dataset")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"), help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--max-epochs", type=int, default=200, help="Maximum training epochs")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training_pipeline(
        data_path=args.data,
        artifacts_dir=args.artifacts_dir,
        seed=args.seed,
        max_epochs=args.max_epochs,
    )
