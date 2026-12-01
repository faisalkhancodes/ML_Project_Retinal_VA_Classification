"""
src/train.py
============
Patient-Grouped Machine Learning Training Pipeline for Predicting Visual Acuity
Group (grouped_VA) from Retinal Biomarkers and Patient Metadata.

Methodological Highlights:
- Strict Patient-ID Grouped Split (GroupShuffleSplit, 0% patient leakage).
- Saves train.csv and test.csv in data/processed/ and project root.
- Leak-Free Preprocessing (ColumnTransformer fit strictly on train split).
- 5-Fold Patient-Grouped Cross-Validation (GroupKFold).
- Compares Logistic Regression, Random Forest, HistGradientBoosting, SGDClassifier (Linear SVM), and KNN.
- Saves best model artifact to checkpoints/best_model.joblib and metadata to checkpoints/model_metadata.json.
"""

from pathlib import Path
import json
import shutil
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


TARGET_COL = "grouped_VA"


def resolve_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Resolves target column and patient group column from DataFrame headers."""
    target = TARGET_COL if TARGET_COL in df.columns else "grouped_VA"
    group = "ID" if "ID" in df.columns else ("patient_id" if "patient_id" in df.columns else df.columns[0])
    return target, group


def find_raw_dataset(raw_dir: Path) -> Path:
    csv_files = list(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found in {raw_dir}.")
    return csv_files[0]


def make_grouped_split(df: pd.DataFrame, target_col: str, group_col: str, test_size: float = 0.2, random_state: int = 42):
    """
    Performs patient-grouped train/test split ensuring zero patient overlap.
    """
    # Filter out rows missing target
    df_clean = df.dropna(subset=[target_col]).copy()
    print(f"Total labelled records: {len(df_clean)} across {df_clean[group_col].nunique()} unique patients.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df_clean, df_clean[target_col], groups=df_clean[group_col]))

    train_df = df_clean.iloc[train_idx].copy().reset_index(drop=True)
    test_df = df_clean.iloc[test_idx].copy().reset_index(drop=True)

    # Verify zero patient overlap
    train_patients = set(train_df[group_col])
    test_patients = set(test_df[group_col])
    overlap = train_patients.intersection(test_patients)
    assert len(overlap) == 0, f"Critical Leakage: {len(overlap)} overlapping patients!"

    print(f"Train set: {len(train_df)} records, {len(train_patients)} patients.")
    print(f"Test set:  {len(test_df)} records, {len(test_patients)} patients.")
    print(f"Zero Patient Overlap Verified: {len(overlap)} overlapping patients.")
    return train_df, test_df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )


def get_candidate_models(random_state: int = 42) -> dict:
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_split=6,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=random_state
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=random_state
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=500,
            solver="lbfgs",
            random_state=random_state
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=6,
            min_samples_leaf=4,
            random_state=random_state
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=7,
            weights="distance",
            n_jobs=-1
        )
    }


def main():
    base_dir = Path(__file__).resolve().parent.parent
    raw_dir = base_dir / "data" / "raw"
    processed_dir = base_dir / "data" / "processed"
    checkpoints_dir = base_dir / "checkpoints"
    figures_dir = base_dir / "outputs" / "figures"

    processed_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw_path = find_raw_dataset(raw_dir)
    print(f"Loading raw dataset from: {raw_path}")
    df = pd.read_csv(raw_path, na_values=["NA", "NaN", "null", ""])

    target_col, group_col = resolve_columns(df)
    print(f"Target column: '{target_col}', Group column: '{group_col}'")

    # Patient-grouped train/test split
    train_df, test_df = make_grouped_split(df, target_col, group_col, test_size=0.2, random_state=42)

    # Save train.csv and test.csv in data/processed and project root
    train_df.to_csv(processed_dir / "train.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)
    shutil.copy2(processed_dir / "train.csv", base_dir / "train.csv")
    shutil.copy2(processed_dir / "test.csv", base_dir / "test.csv")
    print(f"Saved processed datasets to {processed_dir} and copied to root {base_dir}")

    feature_cols = [c for c in train_df.columns if c not in [target_col, group_col]]
    X_train = train_df[feature_cols]
    y_train = train_df[target_col].astype(str)

    preprocessor = build_preprocessor(X_train)
    models = get_candidate_models()
    gkf = GroupKFold(n_splits=5)

    comparison_results = []
    best_score = -1.0
    best_model_name = None
    best_pipeline = None

    print("\n=================================================================")
    print("   PATIENT-GROUPED 5-FOLD CROSS-VALIDATION MODEL COMPARISON     ")
    print("=================================================================")

    # Subsample for CV benchmark speed if training set is very large while preserving patient groups
    cv_sample_df = train_df
    if len(train_df) > 40000:
        unique_pts = train_df[group_col].drop_duplicates().sample(frac=0.35, random_state=42)
        cv_sample_df = train_df[train_df[group_col].isin(unique_pts)].copy().reset_index(drop=True)
        print(f"Using representative group-stratified subset ({len(cv_sample_df)} records, {cv_sample_df[group_col].nunique()} patients) for 5-fold CV benchmarking.")

    X_cv = cv_sample_df[feature_cols]
    y_cv = cv_sample_df[target_col].astype(str)
    groups_cv = cv_sample_df[group_col]

    for name, clf in models.items():
        pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", clf)])
        fold_accs, fold_f1s, fold_precs, fold_recs = [], [], [], []

        for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_cv, y_cv, groups=groups_cv), 1):
            X_tr, y_tr = X_cv.iloc[tr_idx], y_cv.iloc[tr_idx]
            X_val, y_val = X_cv.iloc[val_idx], y_cv.iloc[val_idx]

            pipe.fit(X_tr, y_tr)
            preds = pipe.predict(X_val)

            fold_accs.append(accuracy_score(y_val, preds))
            fold_f1s.append(f1_score(y_val, preds, average="weighted", zero_division=0))
            fold_precs.append(precision_score(y_val, preds, average="weighted", zero_division=0))
            fold_recs.append(recall_score(y_val, preds, average="weighted", zero_division=0))

        mean_acc = float(np.mean(fold_accs))
        std_acc = float(np.std(fold_accs))
        mean_f1 = float(np.mean(fold_f1s))
        std_f1 = float(np.std(fold_f1s))
        mean_prec = float(np.mean(fold_precs))
        mean_rec = float(np.mean(fold_recs))

        comparison_results.append({
            "Model": name,
            "CV Accuracy Mean": mean_acc,
            "CV Accuracy Std": std_acc,
            "CV F1 Mean": mean_f1,
            "CV F1 Std": std_f1,
            "CV Precision Mean": mean_prec,
            "CV Recall Mean": mean_rec,
        })
        print(f"{name:26s} | Acc: {mean_acc*100:5.2f}% (+/- {std_acc*100:4.2f}%) | F1: {mean_f1*100:5.2f}% (+/- {std_f1*100:4.2f}%)")

        if mean_f1 > best_score:
            best_score = mean_f1
            best_model_name = name
            best_pipeline = pipe

    # Save model comparison table
    comp_df = pd.DataFrame(comparison_results).sort_values(by="CV F1 Mean", ascending=False).reset_index(drop=True)
    comp_csv_path = figures_dir / "model_comparison.csv"
    comp_df.to_csv(comp_csv_path, index=False)
    print(f"\nSaved cross-validation model comparison table to {comp_csv_path}")

    # Retrain champion model on full training split
    print(f"\nFitting champion model '{best_model_name}' on the complete training dataset ({len(train_df)} records)...")
    best_estimator = models[best_model_name]
    final_pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", best_estimator)])
    final_pipeline.fit(X_train, y_train)

    artifact = {
        "model_name": best_model_name,
        "pipeline": final_pipeline,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "group_col": group_col,
        "classes": sorted(list(y_train.unique())),
        "cv_f1_score": float(best_score),
        "cv_accuracy": float(comp_df.iloc[0]["CV Accuracy Mean"]),
        "num_train_samples": int(len(train_df)),
        "num_train_patients": int(train_df[group_col].nunique())
    }

    checkpoint_path = checkpoints_dir / "best_model.joblib"
    joblib.dump(artifact, checkpoint_path)
    print(f"Saved best model checkpoint to {checkpoint_path}")

    metadata_path = checkpoints_dir / "model_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump({
            "model_name": best_model_name,
            "cv_f1_score": float(best_score),
            "cv_accuracy": float(comp_df.iloc[0]["CV Accuracy Mean"]),
            "classes": sorted(list(y_train.unique())),
            "feature_cols": feature_cols,
            "num_train_samples": int(len(train_df)),
            "num_train_patients": int(train_df[group_col].nunique())
        }, f, indent=4)
    print(f"Saved model metadata to {metadata_path}")
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
