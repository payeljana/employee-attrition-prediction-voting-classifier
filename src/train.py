"""Employee Attrition Prediction using Hard & Soft Voting Classifiers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

sns.set_theme(style="whitegrid", palette="deep")


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "employee_attrition_voting.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=["attrition"])
    y = (df["attrition"] == "Yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    base_estimators = [
        ("LogisticRegression", LogisticRegression(max_iter=1000, random_state=42)),
        ("RandomForest", RandomForestClassifier(n_estimators=220, max_depth=12, random_state=42, n_jobs=-1)),
        ("SVC_RBF", CalibratedClassifierCV(SVC(C=1.5, random_state=42), cv=3, ensemble=False)),
        ("GradientBoosting", GradientBoostingClassifier(n_estimators=180, learning_rate=0.06, max_depth=3, random_state=42)),
    ]

    hard_voting = VotingClassifier(estimators=base_estimators, voting="hard", n_jobs=-1)
    soft_voting = VotingClassifier(estimators=base_estimators, voting="soft", n_jobs=-1)
    weighted_soft = VotingClassifier(estimators=base_estimators, voting="soft", weights=[1.5, 1.5, 1.0, 2.5], n_jobs=-1)

    all_models = base_estimators + [
        ("Voting_Hard", hard_voting),
        ("Voting_Soft_Uniform", soft_voting),
        ("Voting_Soft_Weighted", weighted_soft),
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    roc_data = {}
    fitted = {}

    for name, clf in all_models:
        pipe = Pipeline([("prep", prep), ("clf", clf)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        pred = pipe.predict(X_test)
        auc_val = None
        if hasattr(pipe, "predict_proba"):
            try:
                prob = pipe.predict_proba(X_test)[:, 1]
                auc_val = round(float(roc_auc_score(y_test, prob)), 4)
                fpr, tpr, _ = roc_curve(y_test, prob)
                roc_data[name] = (fpr, tpr, auc_val)
            except Exception:
                auc_val = None
        cv_acc = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1).mean())
        rows.append(
            {
                "model": name,
                "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
                "roc_auc": auc_val,
                "cv_5fold_accuracy": round(cv_acc, 4),
            }
        )

    comp_df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    comp_df.to_csv(out_dir / "model_comparison.csv", index=False)

    # Plot 1: Accuracy & F1 Comparison Across Base & Voting Classifiers
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=comp_df, x="f1", y="model", hue="model", legend=False, palette="viridis", ax=axes[0])
    axes[0].set_title("Test F1 Score: Base Learners vs Voting Classifiers")
    axes[0].set_ylabel("")

    for name, (fpr, tpr, auc_val) in roc_data.items():
        axes[1].plot(fpr, tpr, linewidth=1.8, label=f"{name} ({auc_val:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[1].set_title("ROC Curves (Soft Voting vs Base Models)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "voting_classifier_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Confusion Matrix for Weighted Soft Voting & Hard Voting
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, mname in zip(axes, ["Voting_Hard", "Voting_Soft_Weighted"]):
        cm = confusion_matrix(y_test, fitted[mname].predict(X_test))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Stay", "Attrition"], yticklabels=["Stay", "Attrition"], ax=ax)
        ax.set_title(f"Confusion Matrix: {mname}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(out_dir / "voting_confusion_matrices.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "attrition_rate": round(float(y.mean()), 4),
        "soft_voting_weights": {"LogisticRegression": 1.5, "RandomForest": 1.5, "SVC_RBF": 1.0, "GradientBoosting": 2.5},
        "models": comp_df.to_dict(orient="records"),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Comparison:")
    print(comp_df.to_string(index=False))
    return results


if __name__ == "__main__":
    run_pipeline()
