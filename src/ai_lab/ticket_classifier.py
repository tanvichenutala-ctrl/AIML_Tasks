import csv
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

PRIORITY_LABELS = ("Low", "Medium", "High", "Critical")
DEFAULT_DATASET_PATH = Path("data/tickets.csv")


@dataclass(frozen=True)
class MisclassifiedTicket:
    """Single misclassified test ticket for error analysis."""

    ticket_id: str
    text: str
    true_label: str
    predicted_label: str
    confidence: float


@dataclass(frozen=True)
class ClassifierResult:
    """Evaluation summary and saved artifact path for the ticket baseline."""

    dataset_path: Path
    total_samples: int
    train_samples: int
    test_samples: int
    cv_macro_f1_mean: float
    cv_macro_f1_std: float
    test_accuracy: float
    classification_report_text: str
    confusion_matrix_values: list[list[int]]
    misclassified: list[MisclassifiedTicket]
    model_path: Path


def load_tickets_csv(
    csv_path: Path = DEFAULT_DATASET_PATH,
) -> tuple[list[str], list[str], list[str]]:
    """Load ticket_id, combined text, and priority labels from CSV."""
    ticket_ids: list[str] = []
    texts: list[str] = []
    labels: list[str] = []

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            ticket_ids.append(row["ticket_id"].strip())
            combined = (
                f"{row['title'].strip()} | {row['description'].strip()} "
                f"| channel={row['channel'].strip()}"
            )
            texts.append(combined)
            labels.append(row["priority"].strip())

    return ticket_ids, texts, labels


def train_and_evaluate_baseline(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_output_path: Path = Path("artifacts/ticket_priority_baseline.joblib"),
    seed: int = 42,
) -> ClassifierResult:
    """Train TF-IDF + LogisticRegression baseline, evaluate, and save artifact."""
    ticket_ids, texts, labels = load_tickets_csv(dataset_path)

    (
        _id_train,
        id_test,
        x_train,
        x_test,
        y_train,
        y_test,
    ) = train_test_split(
        ticket_ids, texts, labels, test_size=0.25, stratify=labels, random_state=seed
    )

    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(
        pipeline, x_train, y_train, cv=cv, scoring="f1_macro"
    )

    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)
    y_prob = pipeline.predict_proba(x_test)

    misclassified: list[MisclassifiedTicket] = []
    for tid, text, true_lbl, pred_lbl, probs in zip(
        id_test, x_test, y_test, y_pred, y_prob, strict=True
    ):
        if true_lbl != pred_lbl:
            misclassified.append(
                MisclassifiedTicket(
                    ticket_id=tid,
                    text=text,
                    true_label=true_lbl,
                    predicted_label=pred_lbl,
                    confidence=float(np.max(probs)),
                )
            )

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_output_path)

    return ClassifierResult(
        dataset_path=dataset_path,
        total_samples=len(texts),
        train_samples=len(x_train),
        test_samples=len(x_test),
        cv_macro_f1_mean=float(cv_scores.mean()),
        cv_macro_f1_std=float(cv_scores.std()),
        test_accuracy=float(accuracy_score(y_test, y_pred)),
        classification_report_text=str(
            classification_report(y_test, y_pred, labels=list(PRIORITY_LABELS))
        ),
        confusion_matrix_values=confusion_matrix(
            y_test, y_pred, labels=list(PRIORITY_LABELS)
        ).tolist(),
        misclassified=misclassified[:20],
        model_path=model_output_path,
    )


def main() -> None:
    result = train_and_evaluate_baseline()
    print("=== Ticket Priority Classifier (TF-IDF + LogisticRegression) ===")
    print(f"Dataset: {result.dataset_path}")
    print(
        f"Samples: total={result.total_samples}, "
        f"train={result.train_samples}, test={result.test_samples}"
    )
    print(
        f"5-Fold CV Macro-F1: {result.cv_macro_f1_mean:.4f} "
        f"+/- {result.cv_macro_f1_std:.4f}"
    )
    print(f"Test Accuracy: {result.test_accuracy:.4f}")
    print("\nPer-class Classification Report:")
    print(result.classification_report_text)
    print(f"Confusion Matrix {list(PRIORITY_LABELS)}: {result.confusion_matrix_values}")
    print(f"\nSaved model to: {result.model_path}")

    print(
        f"\n=== Error Analysis (showing {len(result.misclassified)} misclassified) ==="
    )
    for idx, item in enumerate(result.misclassified, start=1):
        print(
            f"{idx:2d}. {item.ticket_id} true={item.true_label:<8} "
            f"pred={item.predicted_label:<8} conf={item.confidence:.2f} | {item.text}"
        )


if __name__ == "__main__":
    main()
