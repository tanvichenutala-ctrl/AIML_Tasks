from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class DepthScore:
    """Train and test accuracy for a single DecisionTreeClassifier max_depth."""

    max_depth: int
    train_accuracy: float
    test_accuracy: float


@dataclass(frozen=True)
class WorkflowSummary:
    """Summary of AI02 scikit-learn workflow, CV, and threshold results."""

    best_c: float
    best_cv_recall: float
    test_roc_auc: float
    lr_cv_mean: float
    lr_cv_std: float
    rf_cv_mean: float
    rf_cv_std: float
    threshold_for_recall_90: float
    precision_at_threshold: float
    recall_at_threshold: float
    depth_scores: list[DepthScore]
    classification_report_text: str
    confusion_matrix_values: list[list[int]]


def run_breast_cancer_workflow(seed: int = 42) -> WorkflowSummary:
    """Run leak-free Pipeline + GridSearchCV, depth sweep, CV, and threshold check."""
    dataset = load_breast_cancer()
    x, y = dataset.data, dataset.target

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=seed
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0]},
        scoring={"precision": "precision", "recall": "recall", "f1": "f1"},
        refit="recall",
        cv=cv,
    )
    grid.fit(x_train, y_train)

    best_model: Pipeline = grid.best_estimator_
    y_pred = best_model.predict(x_test)
    y_prob = best_model.predict_proba(x_test)[:, 1]

    # Pick the highest threshold that still achieves recall >= 0.90 on test probs
    chosen_threshold = 0.5
    chosen_precision = float(precision_score(y_test, y_pred))
    chosen_recall = float(recall_score(y_test, y_pred))
    for threshold in np.linspace(0.95, 0.05, 19):
        preds_at_t = (y_prob >= threshold).astype(int)
        rec = float(recall_score(y_test, preds_at_t))
        if rec >= 0.90:
            chosen_threshold = float(round(threshold, 2))
            chosen_precision = float(precision_score(y_test, preds_at_t))
            chosen_recall = rec
            break

    # 5-fold CV comparison: LogisticRegression pipeline vs RandomForestClassifier
    lr_scores = cross_val_score(pipeline, x_train, y_train, cv=cv, scoring="accuracy")
    rf = RandomForestClassifier(n_estimators=100, random_state=seed)
    rf_scores = cross_val_score(rf, x_train, y_train, cv=cv, scoring="accuracy")

    # DecisionTreeClassifier max_depth 1..15 to observe overfitting
    depth_scores: list[DepthScore] = []
    for depth in range(1, 16):
        tree = DecisionTreeClassifier(max_depth=depth, random_state=seed)
        tree.fit(x_train, y_train)
        depth_scores.append(
            DepthScore(
                max_depth=depth,
                train_accuracy=float(accuracy_score(y_train, tree.predict(x_train))),
                test_accuracy=float(accuracy_score(y_test, tree.predict(x_test))),
            )
        )

    return WorkflowSummary(
        best_c=float(grid.best_params_["clf__C"]),
        best_cv_recall=float(grid.best_score_),
        test_roc_auc=float(roc_auc_score(y_test, y_prob)),
        lr_cv_mean=float(lr_scores.mean()),
        lr_cv_std=float(lr_scores.std()),
        rf_cv_mean=float(rf_scores.mean()),
        rf_cv_std=float(rf_scores.std()),
        threshold_for_recall_90=chosen_threshold,
        precision_at_threshold=chosen_precision,
        recall_at_threshold=chosen_recall,
        depth_scores=depth_scores,
        classification_report_text=str(
            classification_report(y_test, y_pred, target_names=dataset.target_names)
        ),
        confusion_matrix_values=confusion_matrix(y_test, y_pred).tolist(),
    )


def main() -> None:
    summary = run_breast_cancer_workflow()
    print("=== 1. GridSearchCV (Pipeline: StandardScaler + LogisticRegression) ===")
    print(
        f"Best C (refit='recall'): {summary.best_c} "
        f"| CV recall: {summary.best_cv_recall:.4f}"
    )
    print(f"Test ROC-AUC: {summary.test_roc_auc:.4f}")
    print("\nTest Classification Report:")
    print(summary.classification_report_text)
    print(f"Confusion Matrix: {summary.confusion_matrix_values}")

    print("\n=== 2. Threshold Tuning (target recall >= 0.90) ===")
    print(
        f"Threshold: {summary.threshold_for_recall_90:.2f} -> "
        f"precision={summary.precision_at_threshold:.4f}, "
        f"recall={summary.recall_at_threshold:.4f}"
    )

    print("\n=== 3. 5-Fold Cross-Validation Comparison ===")
    print(
        f"LogisticRegression: {summary.lr_cv_mean:.4f} +/- {summary.lr_cv_std:.4f}"
    )
    print(
        f"RandomForest      : {summary.rf_cv_mean:.4f} +/- {summary.rf_cv_std:.4f}"
    )

    print("\n=== 4. DecisionTreeClassifier max_depth 1..15 (Overfitting Check) ===")
    for row in summary.depth_scores:
        gap = row.train_accuracy - row.test_accuracy
        print(
            f"depth={row.max_depth:2d} | train={row.train_accuracy:.4f} "
            f"| test={row.test_accuracy:.4f} | gap={gap:+.4f}"
        )


if __name__ == "__main__":
    main()
