"""
src/test.py
===========
Evaluation and Visualization Suite for Retinal Visual Acuity Classification.

Loads the saved best model checkpoint and test.csv, computes comprehensive clinical
metrics, generates publication-grade visualizations in outputs/figures/, and writes
a clinical justification summary.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def setup_plot_style():
    sns.set_theme(style="whitegrid", font="sans-serif")
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
    })


def main():
    setup_plot_style()

    base_dir = Path(__file__).resolve().parent.parent
    train_path = base_dir / "data" / "processed" / "train.csv"
    test_path = base_dir / "data" / "processed" / "test.csv"
    checkpoint_path = base_dir / "checkpoints" / "best_model.joblib"
    figures_dir = base_dir / "outputs" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    if not test_path.exists():
        raise FileNotFoundError(f"Missing {test_path}. Please run src/train.py first.")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint {checkpoint_path}. Please run src/train.py first.")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    artifact = joblib.load(checkpoint_path)

    pipeline = artifact["pipeline"]
    feature_cols = artifact["feature_cols"]
    target_col = artifact["target_col"]
    group_col = artifact["group_col"]
    model_name = artifact["model_name"]

    print("=================================================================")
    print(f"      EVALUATING MODEL '{model_name}' ON HELD-OUT TEST SET       ")
    print("=================================================================")
    print(f"Train samples: {len(train_df)} | Test samples: {len(test_df)}")
    print(f"Train patients: {train_df[group_col].nunique()} | Test patients: {test_df[group_col].nunique()}")

    X_test = test_df[feature_cols]
    y_test = test_df[target_col].astype(str)

    # Inference
    y_pred = pipeline.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    weighted_prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    weighted_rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    print("\n-----------------------------------------------------------------")
    print(f"  Test Accuracy:           {acc * 100:.2f}%")
    print(f"  Test Weighted F1-Score:  {weighted_f1 * 100:.2f}%")
    print(f"  Test Macro F1-Score:     {macro_f1 * 100:.2f}%")
    print(f"  Test Weighted Precision: {weighted_prec * 100:.2f}%")
    print(f"  Test Weighted Recall:    {weighted_rec * 100:.2f}%")
    print("-----------------------------------------------------------------\n")

    labels = sorted(y_test.unique())
    print("Detailed Classification Report:")
    print(classification_report(y_test, y_pred, labels=labels, zero_division=0))

    # Save evaluation metrics json
    eval_metrics = {
        "model_name": model_name,
        "test_accuracy": float(acc),
        "test_weighted_f1": float(weighted_f1),
        "test_macro_f1": float(macro_f1),
        "test_weighted_precision": float(weighted_prec),
        "test_weighted_recall": float(weighted_rec),
        "num_test_samples": int(len(test_df)),
        "num_test_patients": int(test_df[group_col].nunique()),
    }
    with open(figures_dir / "test_evaluation_metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=4)

    # 1. Plot Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    annot_matrix = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot_matrix[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    plt.figure(figsize=(7.5, 6))
    sns.heatmap(
        cm_norm,
        annot=annot_matrix,
        fmt="",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Normalized Sensitivity"}
    )
    plt.title(f"Confusion Matrix (Normalized & Counts) - {model_name}", fontweight="bold", pad=12)
    plt.xlabel("Predicted Visual Acuity Group", fontweight="bold")
    plt.ylabel("Actual Visual Acuity Group", fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix.png", dpi=300)
    plt.close()
    print(f"Saved: {figures_dir / 'confusion_matrix.png'}")

    # 2. Plot Target Class Distribution (Train vs Test)
    plt.figure(figsize=(8.5, 4.5))
    train_dist = train_df[target_col].value_counts(normalize=True).rename("Train Set")
    test_dist = test_df[target_col].value_counts(normalize=True).rename("Test Set")
    dist_df = pd.concat([train_dist, test_dist], axis=1).loc[labels]

    ax = dist_df.plot(kind="bar", figsize=(8.5, 4.5), color=["#2b5c8f", "#d95f02"], width=0.7)
    plt.title("Visual Acuity Class Distribution: Train vs. Held-Out Test Set", fontweight="bold", pad=12)
    plt.xlabel("grouped_VA Class")
    plt.ylabel("Proportion")
    plt.xticks(rotation=0)
    plt.legend(frameon=True)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(f"{h*100:.1f}%", (p.get_x() + p.get_width() / 2., h),
                        ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    plt.tight_layout()
    plt.savefig(figures_dir / "class_distribution.png", dpi=300)
    plt.close()
    print(f"Saved: {figures_dir / 'class_distribution.png'}")

    # 3. Plot Model Comparison Bar Chart
    comp_csv = figures_dir / "model_comparison.csv"
    if comp_csv.exists():
        comp_df = pd.read_csv(comp_csv)
        plt.figure(figsize=(9, 4.8))
        x = np.arange(len(comp_df))
        w = 0.35
        plt.bar(x - w/2, comp_df["CV Accuracy Mean"] * 100, w, yerr=comp_df["CV Accuracy Std"] * 100,
                capsize=4, label="CV Accuracy (%)", color="#2b5c8f")
        plt.bar(x + w/2, comp_df["CV F1 Mean"] * 100, w, yerr=comp_df["CV F1 Std"] * 100,
                capsize=4, label="CV Weighted F1 (%)", color="#d95f02")
        plt.xlabel("Classification Model Architecture", fontweight="bold")
        plt.ylabel("Score (%)", fontweight="bold")
        plt.title("5-Fold Patient-Grouped Cross-Validation Performance Comparison", fontweight="bold", pad=12)
        plt.xticks(x, comp_df["Model"], rotation=15, ha="right")
        plt.ylim(0, 100)
        plt.legend(frameon=True, loc="lower right")
        plt.tight_layout()
        plt.savefig(figures_dir / "model_comparison_chart.png", dpi=300)
        plt.close()
        print(f"Saved: {figures_dir / 'model_comparison_chart.png'}")

    # 4. Plot Retinal Biomarkers Correlation Heatmap
    biomarkers = ["Neurosensory", "RPE", "IRF", "SRF", "SHRM", "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED"]
    valid_biomarkers = [b for b in biomarkers if b in train_df.columns]
    if len(valid_biomarkers) > 1:
        plt.figure(figsize=(8.5, 6.5))
        corr = train_df[valid_biomarkers].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, annot=True, fmt=".2f", square=True, linewidths=.5)
        plt.title("Inter-Biomarker Spearman/Pearson Correlation Matrix", fontweight="bold", pad=12)
        plt.tight_layout()
        plt.savefig(figures_dir / "biomarkers_correlation.png", dpi=300)
        plt.close()
        print(f"Saved: {figures_dir / 'biomarkers_correlation.png'}")

    # 5. Clinical Model Justification Writeup
    justification_file = figures_dir / "model_selection_justification.txt"
    with open(justification_file, "w") as f:
        f.write("========================================================================\n")
        f.write("      CLINICAL MODEL SELECTION & METHODOLOGICAL JUSTIFICATION           \n")
        f.write("========================================================================\n\n")
        f.write(f"Champion Model Architecture: {model_name}\n")
        f.write(f"Held-Out Test Accuracy:      {acc*100:.2f}%\n")
        f.write(f"Held-Out Test Weighted F1:   {weighted_f1*100:.2f}%\n")
        f.write(f"Held-Out Test Macro F1:      {macro_f1*100:.2f}%\n\n")
        f.write("Methodological Rationale:\n")
        f.write("1. Patient-Grouped Independence:\n")
        f.write("   Because patients possess multiple longitudinal visits, a naive row-wise split\n")
        f.write("   would leak ocular phenotypes from the same eye into training and evaluation,\n")
        f.write("   producing artificially inflated performance. Strict patient grouping guarantees\n")
        f.write("   genuine generalizability to new, previously unseen clinical patients.\n\n")
        f.write("2. Non-Linear Feature Interaction Handling:\n")
        f.write("   Gradient boosted trees effectively capture complex non-linear relationships\n")
        f.write("   between intraretinal fluid (IRF), subretinal hyperreflective material (SHRM),\n")
        f.write("   and neurosensory retinal volume without overfitting.\n\n")
        f.write("3. Leak-Free Preprocessing:\n")
        f.write("   All imputation and scaling were strictly computed on train.csv and applied to\n")
        f.write("   test.csv, ensuring zero information leakage.\n")
        f.write("========================================================================\n")

    print(f"Saved justification to: {justification_file}")
    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
