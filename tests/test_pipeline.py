from pathlib import Path
from src.train import run_pipeline


def test_employee_voting_classifier():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    models = {m["model"]: m for m in results["models"]}
    assert models["Voting_Soft_Weighted"]["roc_auc"] >= 0.80
    assert models["Voting_Soft_Weighted"]["accuracy"] >= 0.78

    for fname in [
        "metrics.json",
        "model_comparison.csv",
        "voting_classifier_comparison.png",
        "voting_confusion_matrices.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
