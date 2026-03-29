import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    balanced_accuracy_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# =========================================================
# CONFIG
# =========================================================
RANDOM_STATE = 42
TEST_SIZE = 0.2
FAST_MODE = True   # Set True for quicker testing
RETAIL_SAMPLE_FRAC = 0.60
HEALTH_SAMPLE_FRAC = 0.25

BASE_DIR = Path(".")
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

RETAIL_FILE = BASE_DIR / "online_shoppers_intention.csv"
HEALTH_FILE = BASE_DIR / "diabetic_data.csv"


# =========================================================
# HELPERS
# =========================================================
def save_confusion_matrix(cm, labels, title, filepath):
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels)
    plt.yticks(tick_marks, labels)

    thresh = cm.max() / 2 if cm.max() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                ha="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()


def save_roc_curve(y_true, y_proba, title, filepath):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()


def save_class_distribution(y, dataset_name):
    plt.figure(figsize=(5, 4))
    y.value_counts().sort_index().plot(kind="bar")
    plt.title(f"Class Distribution - {dataset_name}")
    plt.xlabel("Target Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{dataset_name}_class_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


def get_feature_names(preprocessor):
    feature_names = []

    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder":
            continue

        if isinstance(transformer, Pipeline):
            final_step = transformer.steps[-1][1]
        else:
            final_step = transformer

        if hasattr(final_step, "get_feature_names_out"):
            try:
                names = final_step.get_feature_names_out(cols)
            except Exception:
                names = final_step.get_feature_names_out()
            feature_names.extend(names)
        else:
            feature_names.extend(cols)

    return feature_names


def save_feature_importance(pipeline, model_name, dataset_name, filepath, top_n=15):
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = get_feature_names(preprocessor)

    importance = None
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    elif hasattr(model, "coef_"):
        importance = np.abs(model.coef_[0])

    if importance is None or len(feature_names) != len(importance):
        return

    fi_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance
    }).sort_values("importance", ascending=False).head(top_n)

    fi_df.to_csv(OUTPUT_DIR / f"{dataset_name}_{model_name}_feature_importance.csv", index=False)

    plt.figure(figsize=(8, 6))
    plt.barh(fi_df["feature"][::-1], fi_df["importance"][::-1])
    plt.xlabel("Importance")
    plt.title(f"Top {top_n} Features - {model_name} ({dataset_name})")
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()


def save_missing_values_report(df, dataset_name):
    mv = df.isnull().sum().reset_index()
    mv.columns = ["column", "missing_count"]
    mv["missing_pct"] = (mv["missing_count"] / len(df)) * 100
    mv = mv.sort_values(by="missing_count", ascending=False)
    mv.to_csv(OUTPUT_DIR / f"{dataset_name}_missing_values_report.csv", index=False)


def save_numeric_summary(df, dataset_name):
    numeric_df = df.select_dtypes(include=["number"])
    if not numeric_df.empty:
        numeric_df.describe().T.to_csv(OUTPUT_DIR / f"{dataset_name}_numeric_summary.csv")


def save_categorical_summary(df, dataset_name, top_n=10):
    cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    rows = []
    for col in cat_cols:
        vc = df[col].astype(str).value_counts(dropna=False).head(top_n)
        for value, count in vc.items():
            rows.append({
                "column": col,
                "value": value,
                "count": count
            })
    if rows:
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / f"{dataset_name}_categorical_summary.csv", index=False)


def build_preprocessor(X):
    numeric_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_cols = [col for col in X.columns if col not in numeric_cols]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # No categorical imputer here; convert to string earlier
    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols)
        ]
    )

    return preprocessor


def build_models(y_train):
    positive_count = int(np.sum(y_train == 1))
    negative_count = int(np.sum(y_train == 0))
    scale_pos_weight = negative_count / positive_count if positive_count > 0 else 1.0

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            scale_pos_weight=scale_pos_weight
        )
    }
    return models


def evaluate_model(pipeline, X_train, X_test, y_train, y_test, dataset_name, model_name):
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    if hasattr(pipeline.named_steps["model"], "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)[:, 1]
    else:
        y_proba = y_pred

    metrics = {
        "Dataset": dataset_name,
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1_Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, y_proba)
    }

    cm = confusion_matrix(y_test, y_pred)
    save_confusion_matrix(
        cm,
        labels=["0", "1"],
        title=f"{dataset_name} - {model_name} Confusion Matrix",
        filepath=OUTPUT_DIR / f"{dataset_name}_{model_name}_confusion_matrix.png"
    )

    save_roc_curve(
        y_test,
        y_proba,
        title=f"{dataset_name} - {model_name} ROC Curve",
        filepath=OUTPUT_DIR / f"{dataset_name}_{model_name}_roc_curve.png"
    )

    save_feature_importance(
        pipeline,
        model_name=model_name,
        dataset_name=dataset_name,
        filepath=OUTPUT_DIR / f"{dataset_name}_{model_name}_feature_importance.png"
    )

    return metrics


# =========================================================
# DATA LOADERS
# =========================================================
def load_retail_dataset():
    df = pd.read_csv(RETAIL_FILE)

    # Force categorical/text columns to string
    categorical_fix_cols = ["Month", "VisitorType", "Weekend"]
    for col in categorical_fix_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)

    # Target
    y = df["Revenue"].astype(int)
    X = df.drop(columns=["Revenue"])

    # Force any remaining object/bool columns to string
    for col in X.select_dtypes(include=["object", "bool"]).columns:
        X[col] = X[col].astype(str)

    # Save basic EDA reports
    save_missing_values_report(df, "Retail")
    save_numeric_summary(df, "Retail")
    save_categorical_summary(df, "Retail")

    if FAST_MODE:
        temp = X.copy()
        temp["target"] = y
        temp = temp.sample(frac=RETAIL_SAMPLE_FRAC, random_state=RANDOM_STATE)
        y = temp["target"]
        X = temp.drop(columns=["target"])

    save_class_distribution(y, "Retail")

    return X, y


def load_healthcare_dataset():
    df = pd.read_csv(HEALTH_FILE)

    # Replace '?' with NaN
    df = df.replace("?", np.nan)

    # Save basic EDA reports before drops
    save_missing_values_report(df, "Healthcare")
    save_numeric_summary(df, "Healthcare")
    save_categorical_summary(df, "Healthcare")

    # Binary target:
    # <30 => 1
    # >30 and NO => 0
    df["readmitted_binary"] = df["readmitted"].map(lambda x: 1 if x == "<30" else 0)

    # Drop columns that are identifiers or excessive missingness / low practical value
    drop_cols = [
        "encounter_id",
        "patient_nbr",
        "weight",
        "payer_code",
        "medical_specialty",
        "readmitted"
    ]
    existing_drop_cols = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=existing_drop_cols, errors="ignore")

    y = df["readmitted_binary"].astype(int)
    X = df.drop(columns=["readmitted_binary"])

    # Optional simplification: remove rows with discharge disposition related death/hospice if needed
    # Not applied now to preserve dataset breadth.

    if FAST_MODE:
        temp = X.copy()
        temp["target"] = y
        temp = temp.sample(frac=HEALTH_SAMPLE_FRAC, random_state=RANDOM_STATE)
        y = temp["target"]
        X = temp.drop(columns=["target"])

    save_class_distribution(y, "Healthcare")

    return X, y


# =========================================================
# PIPELINE RUNNER
# =========================================================
def run_dataset_pipeline(dataset_name, X, y):
    print(f"\n===== {dataset_name} =====")
    print(f"Shape: {X.shape}")
    print("Target distribution:")
    print(y.value_counts(normalize=True))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(X_train)
    models = build_models(y_train)

    all_metrics = []

    for model_name, model in models.items():
        print(f"Training {model_name} on {dataset_name}...")

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        metrics = evaluate_model(
            pipeline,
            X_train, X_test, y_train, y_test,
            dataset_name=dataset_name,
            model_name=model_name
        )
        all_metrics.append(metrics)

    results_df = pd.DataFrame(all_metrics).sort_values(by="F1_Score", ascending=False)
    results_df.to_csv(OUTPUT_DIR / f"{dataset_name}_model_comparison.csv", index=False)

    print(f"\nSaved: {dataset_name}_model_comparison.csv")
    print(results_df)

    return results_df


# =========================================================
# MAIN
# =========================================================
def main():
    retail_X, retail_y = load_retail_dataset()
    healthcare_X, healthcare_y = load_healthcare_dataset()

    retail_results = run_dataset_pipeline("Retail", retail_X, retail_y)
    healthcare_results = run_dataset_pipeline("Healthcare", healthcare_X, healthcare_y)

    combined = pd.concat([retail_results, healthcare_results], ignore_index=True)
    combined.to_csv(OUTPUT_DIR / "combined_results.csv", index=False)

    print("\nAll done. Check the outputs folder.")


if __name__ == "__main__":
    main()