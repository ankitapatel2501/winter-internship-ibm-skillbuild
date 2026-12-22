# Heart Disease Prediction with Deep Learning (PyTorch + Streamlit)

**Project:** Binary Classification of Heart Disease Using a Regularized PyTorch Multilayer Perceptron  
**Dataset:** `heart_disease.csv` (UCI Cleveland Heart Disease Cohort — 303 Raw Rows, 302 Unique Patients)  
**Framework Stack:** Python 3.10, PyTorch `2.14.1`, scikit-learn `1.7.2`, pandas `2.3.3`, Matplotlib `3.10.9`, Streamlit `1.65.0`

---

## 1. Executive Summary

This project implements an end-to-end Deep Learning (DL) pipeline in Python to predict the presence of heart disease (`target = 1`) versus no heart disease (`target = 0`) from 13 structured clinical measurements. Rather than training a neural network in isolation, the project emphasizes sound machine learning engineering:

- **Rigorous Data Auditing & Deduplication:** Removed 1 exact duplicate record (`303 -> 302` rows) before splitting so identical patient profiles never leak across training and evaluation sets.
- **Domain-Aware Missing Value Handling:** Preserved all 302 unique patient records by converting UCI/Kaggle encoded missing markers (`ca = 4`, `thal = 0`) into explicit binary missingness indicator flags (`ca_is_missing`, `thal_is_missing`) plus `NaN` values imputed strictly inside training-fitted pipelines.
- **Leakage-Free Preprocessing:** Performed stratified `60% / 20% / 20%` (`180 / 61 / 61`) splitting prior to fitting imputation, scaling, and one-hot encoding (`24` output features).
- **Regularized PyTorch Architecture (`HeartDiseaseMLP`):** Designed a compact `24 -> 64 -> 32 -> 1` MLP (`3,905` trainable parameters) incorporating `LayerNorm`, `SiLU`, `Dropout`, `AdamW` weight decay, gradient clipping, learning-rate scheduling, and validation early stopping.
- **Cross-Validation & Baseline Benchmarking:** Evaluated via 5-fold stratified cross-validation on the `241`-row development split (`ROC-AUC = 0.9032 ± 0.0286`, `Accuracy = 84.66% ± 4.02%`) and compared on the `61`-row held-out test set against both a naive majority baseline and `LogisticRegression` (`ROC-AUC = 0.8658` vs `0.8561`).
- **Dual Delivery Interfaces & Automated Testing:** Delivered both a CLI inference script (`predict.py`) and an interactive Streamlit web application (`app.py`), backed by a 6-test automated unit and UI test suite (`tests/`).

---

## 2. Project Architecture & File Structure

```text
projectII/
├── heart_disease.csv        # Raw dataset (303 rows, 13 features + target)
├── data_pipeline.py         # Audit, dedup, missingness flags, splits, preprocessor
├── model.py                 # PyTorch TabularDataset & HeartDiseaseMLP
├── train.py                 # 5-fold CV, DL training, baselines, metrics & plots
├── predict.py               # CLI inference tool (--demo, --csv, --json)
├── app.py                   # Streamlit web UI (3 tabs + light/dark mode)
├── requirements.txt         # Pinned Python 3.10 venv dependencies
├── artifacts/
│   ├── heart_disease_mlp.pt # Trained PyTorch weights & model metadata
│   ├── preprocessor.joblib  # Fitted ColumnTransformer (train split only)
│   ├── metrics.json         # Full CV, train/val/test, & baseline metrics
│   ├── training_curves.png  # Epoch curves for loss, accuracy, & ROC-AUC
│   └── evaluation_plots.png # Test confusion matrix, ROC & PR curves
├── tests/
│   ├── test_pipeline.py     # 5 unit/integration tests (pipeline & model)
│   └── test_app.py          # Streamlit AppTest UI flow verification
└── docs/
    ├── project_explanation.md   # Markdown project explanation
    └── project_explanation.docx # Formatted Word (.docx) document
```

### End-to-End Pipeline Flow

1. **Ingestion & Audit (`data_pipeline.py`)**: Reads `heart_disease.csv`, drops `Unnamed: 0`, removes duplicate rows (`303 -> 302`), and flags/maps `ca = 4` and `thal = 0` placeholders to `NaN`.
2. **Stratified Splitting (`data_pipeline.py`)**: Splits clean data into `dev` (`241` rows, 80%) and `test` (`61` rows, 20%), then splits `dev` into `train` (`180` rows, 60% of total) and `val` (`61` rows, 20% of total).
3. **Cross-Validation (`train.py`)**: Runs 5-fold stratified CV on `dev` (`241` rows), fitting a fresh `ColumnTransformer` inside every training fold.
4. **Final Training & Baselines (`train.py`)**: Fits `ColumnTransformer` strictly on `train` (`180` rows), trains `HeartDiseaseMLP` with early stopping on `val_loss`, trains `DummyClassifier` and `LogisticRegression` on the exact same features, and scores all models on `test` (`61` rows).
5. **Inference & Serving (`predict.py`, `app.py`)**: Loads `artifacts/preprocessor.joblib` and `artifacts/heart_disease_mlp.pt` to score single patient profiles or batch CSV uploads.

---

## 3. Dataset Audit & Feature Schema

### 3.1 Clinical Input Schema

| Feature | Type | Clinical Description | Observed Values / Range | Preprocessing Role |
| :--- | :--- | :--- | :--- | :--- |
| `age` | Continuous | Patient age in years | `29` – `77` (mean `54.37`) | Median impute + `StandardScaler` |
| `sex` | Binary | Biological sex (`1` = male, `0` = female) | `{0, 1}` (`207` male, `96` female raw) | Mode impute (passthrough) |
| `cp` | Nominal | Chest pain type (`0`–`3`) | `{0, 1, 2, 3}` | Mode impute + `OneHotEncoder` |
| `trestbps` | Continuous | Resting blood pressure (mm Hg) | `94` – `200` (mean `131.62`) | Median impute + `StandardScaler` |
| `chol` | Continuous | Serum cholesterol (mg/dl) | `126` – `564` (mean `246.26`) | Median impute + `StandardScaler` |
| `fbs` | Binary | Fasting blood sugar > 120 mg/dl (`1` = true) | `{0, 1}` (`45` true raw) | Mode impute (passthrough) |
| `restecg` | Nominal | Resting electrocardiographic results | `{0, 1, 2}` | Mode impute + `OneHotEncoder` |
| `thalach` | Continuous | Maximum heart rate achieved | `71` – `202` (mean `149.65`) | Median impute + `StandardScaler` |
| `exang` | Binary | Exercise-induced angina (`1` = yes) | `{0, 1}` (`99` yes raw) | Mode impute (passthrough) |
| `oldpeak` | Continuous | ST depression induced by exercise vs. rest | `0.0` – `6.2` (mean `1.04`) | Median impute + `StandardScaler` |
| `slope` | Nominal | Slope of peak exercise ST segment | `{0, 1, 2}` | Mode impute + `OneHotEncoder` |
| `ca` | Count | Major vessels colored by fluoroscopy (`0`–`3`; `4` = missing) | `{0, 1, 2, 3, 4}` (`4` in 4 unique rows) | `ca=4 -> NaN`, median impute + `StandardScaler` |
| `thal` | Nominal | Thalassemia test status (`1`–`3`; `0` = missing) | `{0, 1, 2, 3, 0}` (`0` in 2 rows) | `thal=0 -> NaN`, mode impute + `OneHotEncoder` |
| `target` | Target | Heart disease presence (`1` = disease, `0` = none) | `{0: 138, 1: 164}` after dedup | Stratified classification label |

### 3.2 Data Quality Findings & Remediation

1. **Unnamed Index Column**: Raw CSV includes a leading unnamed row index (`Unnamed: 0`). It is dropped during loading so row order cannot leak information into the model.
2. **Duplicate Record Removal**: Indices `163` and `164` in `heart_disease.csv` are identical (`age=38, sex=1, cp=2, trestbps=138, chol=175, thalach=173, ca=4, thal=2, target=1`). Dropping exact duplicates removes 1 row (`303 -> 302`) and guarantees zero train/validation/test overlap.
3. **Encoded Missing Markers (`ca = 4`, `thal = 0`)**: In the standard UCI Cleveland heart disease dataset, `ca` ranges from `0` to `3` and `thal` takes values `1`, `2`, or `3` (remapped from 3/6/7); original missing entries (`?`) appear as `ca = 4` (4 clean rows) and `thal = 0` (2 rows) in this CSV distribution. Rather than discarding those rows or scaling `ca = 4` as a valid vessel count, `sanitize_feature_placeholders()` creates deterministic binary flags (`ca_is_missing`, `thal_is_missing`) and sets `ca = 4` / `thal = 0` to `NaN` so imputation statistics are learned strictly from training splits.
4. **Class Distribution & Stratified Splits**: After deduplication, `302` unique records contain `138` negative (`45.7%`) and `164` positive (`54.3%`) labels:
   - **Train (`180` rows, 60%)**: `82` negative / `98` positive
   - **Validation (`61` rows, 20%)**: `28` negative / `33` positive
   - **Test (`61` rows, 20%)**: `28` negative / `33` positive

---

## 4. Feature Engineering & Preprocessing (`data_pipeline.py`)

To prevent data leakage, `create_stratified_splits()` separates `train`, `val`, and `test` DataFrames **before** `build_preprocessor()` is fitted. The `sklearn.compose.ColumnTransformer` constructs **24 dense `float32`-compatible features**:

- **Numeric (`6` features)**: `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca` -> `SimpleImputer(strategy="median")` -> `StandardScaler()`.
- **Binary & Missingness Flags (`5` features)**: `sex`, `fbs`, `exang`, `ca_is_missing`, `thal_is_missing` -> `SimpleImputer(strategy="most_frequent")`.
- **Nominal Categorical (`13` one-hot features)**:
  - `cp` (`4` columns: `0.0`–`3.0`)
  - `restecg` (`3` columns: `0.0`–`2.0`)
  - `slope` (`3` columns: `0.0`–`2.0`)
  - `thal` (`3` columns: `1.0`–`3.0` after imputing `0` with training mode)
  - Handled via `SimpleImputer(strategy="most_frequent")` -> `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

Nominal integer columns (`cp`, `restecg`, `slope`, `thal`) are one-hot encoded rather than treated as continuous integers so the neural network does not assume artificial ordinal spacing between distinct clinical categories.

---

## 5. Deep Learning Model Architecture (`model.py`)

`HeartDiseaseMLP` is a PyTorch `nn.Module` tailored for small tabular datasets (`180` training rows, `24` features):

```text
Input Tensor (batch_size, 24)
   │
   ├─► Linear(24 → 64) ─► LayerNorm(64) ─► SiLU ─► Dropout(p=0.30)
   │
   ├─► Linear(64 → 32) ─► LayerNorm(32) ─► SiLU ─► Dropout(p=0.25)
   │
   └─► Linear(32 → 1)  ─► Raw Logit (batch_size, 1)  ──► Sigmoid at inference
```

- **Total Trainable Parameters**: `3,905` (`1,600 + 128 + 2,080 + 64 + 33`).
- **Why `LayerNorm` Instead of `BatchNorm1d`?** Normalization across the feature dimension makes training and evaluation invariant to batch size, avoiding batch-statistics instability on small datasets and supporting single-patient (`batch_size = 1`) inference seamlessly.
- **Why `SiLU` + Kaiming Initialization?** Smooth non-zero gradients across negative activations avoid dead neurons while maintaining fast convergence on normalized tabular inputs.
- **Why `BCEWithLogitsLoss`?** Combining `Sigmoid` and binary cross-entropy in log-space provides superior numerical stability during backpropagation; `predict_proba()` applies `torch.sigmoid()` under `torch.inference_mode()`.

---

## 6. Training Methodology & Regularization (`train.py`)

Because neural networks easily memorize small tabular datasets, strong regularization and strict validation controls are applied:

- **Reproducibility**: Fixed seeds (`42`) across Python `random`, NumPy, and PyTorch (`set_seed(42)`).
- **Optimization**: `AdamW(lr=1e-3, weight_decay=1e-2)` with mini-batch `DataLoader(batch_size=32, shuffle=True)` and gradient norm clipping (`max_norm=1.0`).
- **Adaptive LR & Early Stopping**: `ReduceLROnPlateau(mode="min", factor=0.5, patience=8, min_lr=1e-5)` paired with early stopping (`patience=25`) monitoring `val_loss`. The best validation checkpoint is restored automatically (on the final run, **Epoch 12** achieved optimal `val_loss = 0.4333`, stopping at Epoch 37).
- **Architecture Selection via 5-Fold CV on Dev Split (`241` rows)**:
  Three candidate MLP capacities/regularization settings were compared on 5-fold stratified CV inside `dev` (never touching `test`):

| Candidate Configuration | 5-Fold CV Accuracy | 5-Fold CV F1 | 5-Fold CV ROC-AUC | 5-Fold CV Log-Loss |
| :--- | :---: | :---: | :---: | :---: |
| **`(64, 32)`, Dropout `(0.30, 0.25)`, `lr=1e-3`, `wd=1e-2` (Selected)** | **`0.8466 ± 0.0402`** | **`0.8590 ± 0.0381`** | **`0.9032 ± 0.0286`** | **`0.3841`** |
| `(32,)`, Dropout `(0.35,)`, `lr=1e-3`, `wd=5e-2` | `0.8382 ± 0.0482` | `0.8512 ± 0.0449` | `0.8963 ± 0.0396` | `0.3910` |
| `(32, 16)`, Dropout `(0.40, 0.30)`, `lr=8e-4`, `wd=5e-2` | `0.8132 ± 0.0496` | `0.8319 ± 0.0467` | `0.8905 ± 0.0448` | `0.4102` |

---

## 7. Evaluation Results & Baseline Comparison

### 7.1 5-Fold Stratified Cross-Validation on Development Split (`241` rows)

| Model | Acc (mean ± std) | Prec (mean ± std) | Rec (mean ± std) | F1 (mean ± std) | ROC-AUC (mean ± std) | Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch MLP (`HeartDiseaseMLP`)** | `0.847 ± 0.040` | `0.856 ± 0.029` | `0.863 ± 0.051` | `0.859 ± 0.038` | **`0.903 ± 0.029`** | **`0.384`** |
| **Logistic Regression Baseline** | `0.847 ± 0.048` | `0.844 ± 0.057` | `0.885 ± 0.024` | `0.864 ± 0.039` | `0.901 ± 0.029` | `0.389` |

*(Full 4-decimal CV metrics in `artifacts/metrics.json`: PyTorch MLP Acc `0.8466 ± 0.0402`, F1 `0.8590 ± 0.0381`, ROC-AUC `0.9032 ± 0.0286`, Log-Loss `0.3841 ± 0.0603`; Logistic Regression Acc `0.8467 ± 0.0477`, F1 `0.8636 ± 0.0392`, ROC-AUC `0.9011 ± 0.0289`, Log-Loss `0.3887 ± 0.0654`.)*

### 7.2 PyTorch MLP Across Splits (Best Checkpoint: Epoch 12)

| Split | N | Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC | Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | `180` | `0.883` | `0.867` | `0.929` | `0.897` | `0.941` | `0.944` | `0.319` |
| **Validation** | `61` | `0.820` | `0.844` | `0.818` | `0.831` | `0.882` | `0.889` | `0.433` |
| **Held-Out Test** | `61` | `0.721` | `0.767` | `0.697` | `0.730` | `0.866` | `0.897` | `0.454` |

*(4-decimal values in `artifacts/metrics.json` — Train: Acc `0.8833`, Prec `0.8667`, Rec `0.9286`, F1 `0.8966`, ROC-AUC `0.9413`, PR-AUC `0.9436`, Loss `0.3185`; Val: Acc `0.8197`, Prec `0.8438`, Rec `0.8182`, F1 `0.8308`, ROC-AUC `0.8820`, PR-AUC `0.8889`, Loss `0.4333`; Test: Acc `0.7213`, Prec `0.7667`, Rec `0.6970`, F1 `0.7302`, ROC-AUC `0.8658`, PR-AUC `0.8971`, Loss `0.4543`.)*

### 7.3 Held-Out Test Set Benchmark (`61` rows)

| Model | Accuracy | F1 Score | ROC-AUC | PR-AUC | Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Majority Class Baseline (`DummyClassifier`)** | `0.5410` | `0.7021` | `0.5000` | `0.5410` | `7.3985` |
| **Logistic Regression Baseline** | **`0.7705`** | **`0.7812`** | `0.8561` | `0.8852` | `0.4960` |
| **PyTorch MLP (DL)** | `0.7213` | `0.7302` | **`0.8658`** | **`0.8971`** | **`0.4543`** |

**Test Confusion Matrix (`HeartDiseaseMLP` at threshold `0.50`)**:

| True \ Predicted | No Disease (`0`) | Heart Disease (`1`) |
| :--- | :---: | :---: |
| **No Disease (`0`, n=28)** | `21` (TN) | `7` (FP) |
| **Heart Disease (`1`, n=33)** | `10` (FN) | `23` (TP) |

**Key Observations:**
1. **Superior Probability Ranking & Calibration**: On the held-out test set, `HeartDiseaseMLP` outperforms `LogisticRegression` on threshold-independent **ROC-AUC (`0.8658` vs `0.8561`)**, **PR-AUC (`0.8971` vs `0.8852`)**, and **Log-Loss (`0.4543` vs `0.4960`)**, and achieves `0.9032` mean ROC-AUC in 5-fold CV.
2. **Small-Sample Variance at Fixed 0.50 Threshold**: Because the single test split contains `61` rows, 3 misclassified borderline cases shift accuracy by ~5 percentage points (`72.1%` vs `77.0%`). In medical screening contexts where false negatives (`10` FN above) carry high risk, lowering the classification threshold interactively (supported in both `predict.py --threshold` and the Streamlit dashboard) increases recall.

![PyTorch HeartDiseaseMLP Training and Validation Curves](../artifacts/training_curves.png)

![Held-Out Test Confusion Matrix, ROC Curve, and Precision-Recall Curve](../artifacts/evaluation_plots.png)

---

## 8. Inference CLI & Streamlit Web Application

### 8.1 CLI Inference (`predict.py`)

`predict.py` loads `artifacts/preprocessor.joblib` and `artifacts/heart_disease_mlp.pt`, validates all 13 raw columns, runs `sanitize_feature_placeholders()` (so `ca=4` and `thal=0` are safely flagged and imputed), and outputs probabilities and predictions:

```bash
# Run demonstration predictions on two sample profiles
.venv/bin/python predict.py --demo

# Score a single JSON patient record with a custom decision threshold
.venv/bin/python predict.py --threshold 0.40 --json '{"age": 55, "sex": 1, "cp": 2, "trestbps": 135, "chol": 250, "fbs": 0, "restecg": 1, "thalach": 160, "exang": 0, "oldpeak": 1.2, "slope": 1, "ca": 0, "thal": 2}'

# Score a batch CSV file
.venv/bin/python predict.py --csv path/to/patients.csv
```

### 8.2 Streamlit Web Interface (`app.py`)

`app.py` provides a responsive, light/dark-themed dashboard with three core views:

1. **Header & KPI Strip**: Displays 5-fold CV ROC-AUC (`0.903`), 5-fold CV accuracy (`84.7%`), held-out test ROC-AUC (`0.866`), best convergence epoch (`Epoch 12`), and a Light/Dark theme toggle.
2. **Single Patient Predictor Tab**:
   - Interactive clinical sliders and selectors grouped by Demographics & Vitals, Symptoms & Resting ECG, and Exercise Stress & Imaging.
   - One-click preset profiles (`Low-Risk`, `High-Risk`, `Missing-Data (ca=4, thal=0)`).
   - Adjustable Decision Threshold (`0.20`–`0.80`), risk-tier badge (`Low Risk`, `Moderate / Borderline Risk`, `High Risk`), active missingness-flag notifications, and live **What-If Sensitivity Perturbations** computed by running PyTorch inference on modified inputs.
3. **Batch CSV Scoring Tab**:
   - Drag-and-drop CSV upload or instant scoring on 30 sample rows from `heart_disease.csv`.
   - Displays batch KPIs, an interactive Altair probability distribution histogram, scored preview table, and one-click CSV download.
4. **Model Diagnostics Tab**:
   - Full CV and test comparison table plus rendered training and evaluation plots.

---

## 9. Verification, Testing & Quick Start

### 9.1 Automated Test Suite (`tests/`)

Running `.venv/bin/python -m unittest discover -s tests -v` executes `6` automated tests (`0.816s`, all passing):

- **`tests/test_pipeline.py` (5 tests)**:
  1. `test_load_and_deduplicate`: Confirms `303 -> 302` deduplication, `4` missing `ca` flags, and `2` missing `thal` flags.
  2. `test_sanitize_feature_placeholders_sets_flags`: Verifies `ca=4` and `thal=0` map to `NaN` with `1` flags.
  3. `test_stratified_splits_are_disjoint_and_leak_free`: Confirms zero overlap between train, val, and test splits and `NaN`-free preprocessing outputs.
  4. `test_model_forward_and_probabilities`: Checks logit shapes `(B, 1)` and probabilities in `[0, 1]`.
  5. `test_saved_artifacts_round_trip_inference`: Verifies saved checkpoint + preprocessor round-trip prediction on `ca=4, thal=0`.
- **`tests/test_app.py` (1 Streamlit `AppTest`)**:
  - Verifies zero exceptions/errors on startup, light/dark theme toggling, `Low-Risk` and `Missing-Data` preset updates, and 30-row batch scoring in `app.py`.

### 9.2 Environment & Run Commands

```bash
# 1. Create and activate dependencies in isolated Python 3.10 venv
/opt/homebrew/bin/python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Train model, run 5-fold CV, and regenerate artifacts & plots
.venv/bin/python train.py

# 3. Run unit & Streamlit UI tests
.venv/bin/python -m unittest discover -s tests -v

# 4. Launch Streamlit web interface (running locally on port 8502)
.venv/bin/streamlit run app.py --server.port 8502 --server.headless true --browser.gatherUsageStats false
```

---

## 10. Limitations & Future Work

- **Dataset Scale**: With `302` unique records, single held-out test splits have noticeable sampling variance; training and validating on larger multi-center clinical cohorts would improve generalization confidence.
- **Clinical Calibration & Thresholding**: Before any real-world screening use, probability calibration (e.g., temperature scaling / isotonic regression on validation data) and recall-prioritized clinical thresholds should be established with domain clinicians.
- **Disclaimer**: This application and model are built strictly for educational and demonstration purposes on the public UCI Heart Disease dataset and must not be used for medical diagnosis or clinical decision-making.
