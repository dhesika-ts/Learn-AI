import pandas as pd
from mlflow.tracking import MlflowClient

from src.train import EXPERIMENT_NAME, MODEL_NAME, train_model


def test_training_saves_model_and_logs_required_metrics(tmp_path) -> None:
    rows = []
    for index in range(40):
        priority = "Critical" if index % 2 else "High"
        description = (
            f"Payment failure error ticket number {index}"
            if priority == "Critical"
            else f"Successful account update ticket number {index}"
        )
        rows.append(
            {"Ticket Description": description, "Ticket Priority": priority}
        )

    data_path = tmp_path / "tickets.csv"
    model_path = tmp_path / "artifacts" / "model.joblib"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    pd.DataFrame(rows).to_csv(data_path, index=False)

    result = train_model(data_path, model_path, tracking_uri)

    assert model_path.is_file()
    assert result["model_name"] == MODEL_NAME
    assert 0.0 <= result["accuracy"] <= 1.0
    assert 0.0 <= result["f1"] <= 1.0

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.data.params["model_name"] == MODEL_NAME
    assert run.data.metrics["training_duration_seconds"] >= 0
    assert run.data.metrics["accuracy"] == result["accuracy"]
    assert run.data.metrics["f1"] == result["f1"]
    assert run.data.metrics["inference_latency_p50_ms"] >= 0
    assert run.data.metrics["inference_latency_p95_ms"] >= 0
