import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from sqlalchemy import create_engine, text

from src.pipeline import fetch_dataset, run_pipeline


def sample_parquet():
    rows = []
    for i in range(120):
        churn = i % 3 == 0
        rows.append({
            "customerID": f"customer-{i}",
            "gender": "Female" if i % 2 else "Male",
            "SeniorCitizen": i % 2,
            "Partner": "Yes" if i % 2 else "No",
            "Dependents": "No",
            "tenure": i % 50 + 1,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic" if churn else "DSL",
            "OnlineSecurity": "No" if churn else "Yes",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month" if churn else "One year",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 80.0 if churn else 40.0,
            "TotalCharges": "" if i == 0 else str(i * 40),
            "Churn": "Yes" if churn else "No",
        })
    buffer = io.BytesIO()
    pd.DataFrame(rows).to_parquet(buffer, index=False)
    return buffer.getvalue()


class PipelineTests(unittest.TestCase):
    def test_fetch_uses_api_metadata_and_downloads_dataset(self):
        metadata = Mock()
        metadata.status_code = 200
        metadata.json.return_value = {
            "data_set_description": {
                "id": "42178",
                "parquet_url": "https://openml.org/datasets/test.pq",
            }
        }
        data = Mock(content=b"parquet", status_code=200)
        with patch("src.pipeline.requests.get", side_effect=[metadata, data]) as get:
            self.assertEqual(fetch_dataset(), b"parquet")
        self.assertEqual(get.call_count, 2)
        metadata.raise_for_status.assert_called_once()
        data.raise_for_status.assert_called_once()

    def test_fetch_rejects_untrusted_download_host(self):
        metadata = Mock(status_code=200)
        metadata.json.return_value = {
            "data_set_description": {
                "id": "42178", "parquet_url": "https://example.com/data.pq"
            }
        }
        with patch("src.pipeline.requests.get", return_value=metadata) as get:
            with self.assertRaises(ValueError):
                fetch_dataset()
        self.assertEqual(get.call_count, 1)

    def test_fetch_rejects_redirect_from_metadata_endpoint(self):
        metadata = Mock(status_code=301)
        with patch("src.pipeline.requests.get", return_value=metadata) as get:
            with self.assertRaisesRegex(ValueError, "redirect"):
                fetch_dataset()
        self.assertEqual(get.call_count, 1)
        metadata.json.assert_not_called()

    def test_full_flow_persists_data_metrics_and_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch("src.pipeline.fetch_dataset", return_value=sample_parquet()):
                metrics = run_pipeline(root)
                run_pipeline(root)
            engine = create_engine(f"sqlite:///{(root / 'data' / 'telco.db').as_posix()}")
            with engine.connect() as conn:
                count = conn.execute(text("SELECT COUNT(*) FROM customers")).scalar_one()
                missing = conn.execute(text(
                    "SELECT COUNT(*) FROM customers WHERE TotalCharges IS NULL"
                )).scalar_one()
            engine.dispose()
            self.assertEqual(count, 120)
            self.assertEqual(missing, 1)
            self.assertEqual(metrics["train_rows"] + metrics["test_rows"], 120)
            self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), metrics["test_rows"])
            self.assertTrue((root / "outputs" / "model.joblib").is_file())
            self.assertEqual(
                json.loads((root / "outputs" / "metrics.json").read_text(encoding="utf-8")),
                metrics,
            )
            status = json.loads((root / "outputs" / "run_status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["status"], "complete")
            self.assertEqual(len(status["source_sha256"]), 64)
            predictions = pd.read_csv(root / "outputs" / "test_predictions.csv")
            self.assertEqual(len(predictions), metrics["test_rows"])
            self.assertEqual(set(predictions.columns), {"customerID", "actual", "predicted", "probability"})

    def test_invalid_data_does_not_replace_existing_database(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch("src.pipeline.fetch_dataset", return_value=sample_parquet()):
                run_pipeline(root)
            with patch("src.pipeline.fetch_dataset", return_value=b"not parquet"):
                with self.assertRaises(Exception):
                    run_pipeline(root)
            engine = create_engine(f"sqlite:///{(root / 'data' / 'telco.db').as_posix()}")
            with engine.connect() as conn:
                self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM customers")).scalar_one(), 120)
            engine.dispose()

    def test_failed_training_marks_outputs_as_stale(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch("src.pipeline.fetch_dataset", return_value=sample_parquet()):
                run_pipeline(root)
                with patch("src.pipeline.train_model", side_effect=RuntimeError("training failed")):
                    with self.assertRaisesRegex(RuntimeError, "training failed"):
                        run_pipeline(root)
            status = json.loads((root / "outputs" / "run_status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["status"], "failed")

    def test_non_numeric_total_charges_are_rejected(self):
        frame = pd.read_parquet(io.BytesIO(sample_parquet()))
        frame.loc[1, "TotalCharges"] = "invalid"
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch("src.pipeline.fetch_dataset", return_value=buffer.getvalue()):
                with self.assertRaisesRegex(ValueError, "TotalCharges"):
                    run_pipeline(root)
            self.assertFalse((root / "data" / "telco.db").exists())


if __name__ == "__main__":
    unittest.main()
