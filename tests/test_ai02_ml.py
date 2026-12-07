from pathlib import Path

import joblib

from ai_lab.ml_workflow import run_breast_cancer_workflow
from ai_lab.ticket_classifier import train_and_evaluate_baseline


def test_breast_cancer_workflow_and_threshold() -> None:
    summary = run_breast_cancer_workflow(seed=42)
    assert summary.test_roc_auc > 0.95
    assert summary.recall_at_threshold >= 0.90
    assert len(summary.depth_scores) == 15
    deepest = summary.depth_scores[-1]
    assert deepest.train_accuracy >= deepest.test_accuracy


def test_ticket_classifier_baseline_and_model_roundtrip(tmp_path: Path) -> None:
    model_file = tmp_path / "ticket_baseline.joblib"
    result = train_and_evaluate_baseline(model_output_path=model_file, seed=42)

    assert result.total_samples == 800
    assert result.cv_macro_f1_mean > 0.80
    assert result.test_accuracy > 0.80
    assert model_file.exists()

    loaded_pipeline = joblib.load(model_file)
    preds = loaded_pipeline.predict(
        ["Production site not loading | The main website shows a 500 error"]
    )
    assert preds[0] == "Critical"
