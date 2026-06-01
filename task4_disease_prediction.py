# =============================================================
# TASK 4: Disease Prediction from Medical Data — CodeAlpha ML Internship
# =============================================================
# Objective  : Predict disease likelihood from patient data
# Diseases   : Heart Disease, Diabetes, Breast Cancer
# Algorithms : SVM, Logistic Regression, Random Forest, XGBoost
# Datasets   : UCI ML Repository (auto-downloaded via sklearn / ucimlrepo)
# =============================================================
# Install requirements:
#   pip install scikit-learn xgboost matplotlib seaborn ucimlrepo
# =============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    classification_report, confusion_matrix
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("  ⚠  XGBoost not installed — using GradientBoosting as substitute.")
    print("     Install with: pip install xgboost")


# ------------------------------------------------------------------
# 1. LOAD DATASETS
# ------------------------------------------------------------------
def load_heart_disease():
    """
    Heart Disease from UCI via ucimlrepo (fetches automatically).
    Falls back to synthetic data if offline.
    """
    try:
        from ucimlrepo import fetch_ucirepo
        heart = fetch_ucirepo(id=45)   # Cleveland heart disease
        X = heart.data.features.copy()
        y = heart.data.targets.copy().squeeze()
        y = (y > 0).astype(int)        # Binary: 0=no disease, 1=disease
        X = X.apply(pd.to_numeric, errors="coerce").fillna(X.median(numeric_only=True))
        print(f"  Heart Disease dataset loaded — {X.shape[0]} samples, {X.shape[1]} features.")
        return X.values, y.values, list(X.columns)
    except Exception as e:
        print(f"  ⚠  Could not fetch Heart Disease dataset ({e}). Using synthetic data.")
        return _synthetic_dataset(303, 13, "Heart Disease")


def load_diabetes():
    """
    Pima Indians Diabetes dataset.
    Tries ucimlrepo first, then sklearn-compatible synthetic fallback.
    """
    try:
        from ucimlrepo import fetch_ucirepo
        diabetes = fetch_ucirepo(id=34)
        X = diabetes.data.features
        y = diabetes.data.targets.squeeze()
        X = X.apply(pd.to_numeric, errors="coerce").fillna(X.median(numeric_only=True))
        print(f"  Diabetes dataset loaded — {X.shape[0]} samples, {X.shape[1]} features.")
        return X.values, y.values, list(X.columns)
    except Exception as e:
        print(f"  ⚠  Could not fetch Diabetes dataset ({e}). Using synthetic data.")
        return _synthetic_dataset(768, 8, "Diabetes")


def load_breast_cancer_data():
    """Load sklearn's built-in Breast Cancer dataset."""
    data = load_breast_cancer()
    print(f"  Breast Cancer dataset loaded — {data.data.shape[0]} samples, "
          f"{data.data.shape[1]} features.")
    return data.data, data.target, list(data.feature_names)


def _synthetic_dataset(n, f, name):
    """Simple synthetic binary classification dataset as fallback."""
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=n, n_features=f, n_informative=max(f-3,3),
                               random_state=42)
    feature_names = [f"feature_{i+1}" for i in range(f)]
    print(f"  Synthetic {name} dataset generated — {n} samples, {f} features.")
    return X, y, feature_names


# ------------------------------------------------------------------
# 2. MODEL DEFINITIONS
# ------------------------------------------------------------------
def get_models():
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "SVM":                 SVC(kernel="rbf", probability=True, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=200,
                                                      max_depth=8,
                                                      random_state=42),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=6,
            learning_rate=0.05, use_label_encoder=False,
            eval_metric="logloss", random_state=42
        )
    else:
        models["GradientBoosting"] = GradientBoostingClassifier(
            n_estimators=200, max_depth=4, random_state=42
        )
    return models


# ------------------------------------------------------------------
# 3. TRAIN & EVALUATE
# ------------------------------------------------------------------
def train_and_evaluate(X, y, dataset_name, feature_names):
    """Full pipeline: scale → split → cross-val → hold-out eval → plots."""
    print(f"\n{'='*60}")
    print(f"  Dataset : {dataset_name}")
    print(f"  Samples : {len(y)}  |  Positive rate : {y.mean():.1%}")
    print(f"{'='*60}")

    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )

    models   = get_models()
    results  = []
    cv       = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        # 5-Fold CV
        cv_scores = cross_val_score(model, X_train, y_train,
                                    cv=cv, scoring="roc_auc")
        # Hold-out
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        row = {
            "Model":         name,
            "CV ROC-AUC":    round(cv_scores.mean(),           4),
            "CV Std":        round(cv_scores.std(),            4),
            "Accuracy":      round(accuracy_score(y_test, y_pred),  4),
            "Precision":     round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall":        round(recall_score(y_test, y_pred,    zero_division=0), 4),
            "F1-Score":      round(f1_score(y_test, y_pred,        zero_division=0), 4),
            "Test ROC-AUC":  round(roc_auc_score(y_test, y_proba), 4),
        }
        results.append(row)
        print(f"\n  ── {name} ──")
        print(f"  CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(classification_report(y_test, y_pred,
                                    target_names=["Negative", "Positive"]))

    results_df = pd.DataFrame(results)
    print("\n  Results Summary:")
    print(results_df.to_string(index=False))

    _plot_disease_results(models, X_test, y_test, results_df,
                          feature_names, dataset_name)
    return results_df, models, scaler


# ------------------------------------------------------------------
# 4. VISUALISATION
# ------------------------------------------------------------------
def _plot_disease_results(models, X_test, y_test, results_df,
                          feature_names, dataset_name):
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(f"Disease Prediction — {dataset_name}", fontsize=15, fontweight="bold")

    palette = ["#e74c3c", "#2ecc71", "#3498db", "#9b59b6"]

    # ── ROC Curves ──────────────────────────────────────────────
    ax = axes[0, 0]
    for (name, model), color in zip(models.items(), palette):
        fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC Curves")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # ── Metric Comparison ────────────────────────────────────────
    ax = axes[0, 1]
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "Test ROC-AUC"]
    x = np.arange(len(metrics))
    width = 0.2
    for i, (_, row) in enumerate(results_df.iterrows()):
        ax.bar(x + i * width, row[metrics].values, width,
               label=row["Model"], color=palette[i % len(palette)], alpha=0.85)
    ax.set_xticks(x + width * (len(results_df) - 1) / 2)
    ax.set_xticklabels(metrics, rotation=15, fontsize=8)
    ax.set_ylim(0, 1.1); ax.set_title("Model Metrics")
    ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)

    # ── Confusion Matrix (best F1) ───────────────────────────────
    ax = axes[1, 0]
    best_name = results_df.loc[results_df["F1-Score"].idxmax(), "Model"]
    best_model = models[best_name]
    cm = confusion_matrix(y_test, best_model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax,
                xticklabels=["Negative", "Positive"],
                yticklabels=["Negative", "Positive"])
    ax.set_title(f"Confusion Matrix — {best_name}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

    # ── Feature Importance (Random Forest) ──────────────────────
    ax = axes[1, 1]
    rf = models.get("Random Forest")
    if rf and hasattr(rf, "feature_importances_"):
        importances = rf.feature_importances_
        idx = np.argsort(importances)[-15:]          # top 15
        ax.barh(np.array(feature_names)[idx],
                importances[idx], color="#3498db", alpha=0.85)
        ax.set_title("Top-15 Feature Importance (RF)")
        ax.set_xlabel("Importance"); ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fname = f"task4_{dataset_name.replace(' ', '_').lower()}_results.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n  📊 Plot saved → {fname}")


# ------------------------------------------------------------------
# 5. PATIENT RISK PREDICTOR (demo)
# ------------------------------------------------------------------
def predict_patient_risk(model, scaler, feature_names, dataset_name):
    """Interactive demo: predict risk for a single patient."""
    print(f"\n{'='*60}")
    print(f"  DEMO: Predict Patient Risk — {dataset_name}")
    print(f"{'='*60}")

    # Use mean-like dummy values (replace with real patient data)
    patient_values = np.zeros(len(feature_names))
    patient_df     = pd.DataFrame([patient_values], columns=feature_names)
    X_scaled       = scaler.transform(patient_df)

    prob  = model.predict_proba(X_scaled)[0][1]
    label = "⚠️  HIGH RISK" if prob > 0.5 else "✅  LOW RISK"
    print(f"  Positive Probability : {prob:.2%}")
    print(f"  Assessment           : {label}")


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*62)
    print("  CodeAlpha ML — Task 4: Disease Prediction from Medical Data")
    print("="*62)

    all_results = {}

    # ── 1. Heart Disease ─────────────────────────────────────────
    print("\n  Loading Heart Disease dataset …")
    X_h, y_h, fn_h = load_heart_disease()
    res_h, mdls_h, scaler_h = train_and_evaluate(
        X_h, y_h, "Heart Disease", fn_h
    )
    all_results["Heart Disease"] = res_h
    predict_patient_risk(mdls_h["Random Forest"], scaler_h,
                         fn_h, "Heart Disease")

    # ── 2. Diabetes ──────────────────────────────────────────────
    print("\n  Loading Diabetes dataset …")
    X_d, y_d, fn_d = load_diabetes()
    res_d, mdls_d, scaler_d = train_and_evaluate(
        X_d, y_d, "Diabetes", fn_d
    )
    all_results["Diabetes"] = res_d
    predict_patient_risk(mdls_d["Random Forest"], scaler_d,
                         fn_d, "Diabetes")

    # ── 3. Breast Cancer ─────────────────────────────────────────
    print("\n  Loading Breast Cancer dataset …")
    X_b, y_b, fn_b = load_breast_cancer_data()
    res_b, mdls_b, scaler_b = train_and_evaluate(
        X_b, y_b, "Breast Cancer", fn_b
    )
    all_results["Breast Cancer"] = res_b
    predict_patient_risk(mdls_b["Random Forest"], scaler_b,
                         fn_b, "Breast Cancer")

    # ── Combined Summary ─────────────────────────────────────────
    print("\n" + "="*62)
    print("  COMBINED RESULTS SUMMARY (Best model per dataset by F1)")
    print("="*62)
    for dataset, df in all_results.items():
        best = df.loc[df["F1-Score"].idxmax()]
        print(f"\n  {dataset}")
        print(f"    Best Model : {best['Model']}")
        print(f"    F1-Score   : {best['F1-Score']:.4f}")
        print(f"    ROC-AUC    : {best['Test ROC-AUC']:.4f}")
        print(f"    Accuracy   : {best['Accuracy']:.4f}")

    print("\n  ✅ Task 4 complete!\n")
