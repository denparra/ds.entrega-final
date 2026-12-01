"""Download, prepare, persist and model the OpenML Telco churn dataset."""

import hashlib
import io
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import duckdb
import joblib
import pandas as pd
import polars as pl
import requests
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import Column, Float, Integer, MetaData, String, Table, URL, create_engine, delete, insert


DATASET_ID = "42178"
API_URL = f"https://openml.org/api/v1/json/data/{DATASET_ID}"
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL
COLUMNS = ["customerID"] + FEATURES + ["Churn"]


def fetch_dataset() -> bytes:
    """Retrieve the pinned dataset's metadata and its public Parquet file."""
    timeout = float(os.getenv("OPENML_TIMEOUT_SECONDS", "30"))
    if timeout <= 0:
        raise ValueError("OPENML_TIMEOUT_SECONDS must be positive.")
    response = requests.get(API_URL, timeout=timeout, allow_redirects=False)
    response.raise_for_status()
    if 300 <= response.status_code < 400:
        raise ValueError("Unexpected redirect from the metadata endpoint.")
    metadata = response.json()["data_set_description"]
    url = metadata["parquet_url"]
    parsed = urlparse(url)
    if (metadata.get("id") != DATASET_ID or parsed.scheme != "https"
            or parsed.hostname not in {"openml.org", "www.openml.org"}
            or parsed.port not in (None, 443) or parsed.username or parsed.password):
        raise ValueError("OpenML returned an unexpected dataset or download URL.")
    download = requests.get(url, timeout=timeout, allow_redirects=False)
    download.raise_for_status()
    if 300 <= download.status_code < 400:
        raise ValueError("Unexpected redirect while downloading the dataset.")
    return download.content


def prepare_data(raw: bytes) -> list[dict]:
    """Normalize with Polars, validate, then select the analytical table in DuckDB."""
    frame = pl.read_parquet(io.BytesIO(raw))
    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    totals = frame.select(pl.col("TotalCharges").cast(pl.String).str.strip_chars().alias("raw"))
    totals = totals.with_columns(pl.col("raw").cast(pl.Float64, strict=False).alias("number"))
    invalid_totals = totals.filter(
        pl.col("raw").is_not_null() & (pl.col("raw") != "") & pl.col("number").is_null()
    ).height
    if invalid_totals:
        raise ValueError(f"TotalCharges contains {invalid_totals} invalid non-empty values.")
    frame = frame.select(COLUMNS).with_columns(
        pl.col("TotalCharges").cast(pl.String).str.strip_chars().cast(pl.Float64, strict=False),
        pl.col("MonthlyCharges").cast(pl.Float64, strict=True),
        pl.col("tenure").cast(pl.Int64, strict=True),
        pl.col("SeniorCitizen").cast(pl.Int64, strict=True),
        pl.col("customerID").cast(pl.String).str.strip_chars(),
        pl.col("Churn").cast(pl.String).str.strip_chars(),
    )
    ids = frame["customerID"]
    if frame.is_empty() or ids.null_count() or (ids == "").any() or ids.n_unique() != len(frame):
        raise ValueError("Customer IDs must be present and unique.")
    if frame["Churn"].null_count() or not set(frame["Churn"].unique().to_list()) == {"Yes", "No"}:
        raise ValueError("Churn must contain both Yes and No labels without nulls.")
    with duckdb.connect() as connection:
        connection.register("prepared_customers", frame.to_arrow())
        table = connection.execute("SELECT * FROM prepared_customers ORDER BY customerID").to_arrow_table()
    return table.to_pylist()


def persist_customers(rows: list[dict], database: Path) -> None:
    """Replace only this project's table in a transaction."""
    database.parent.mkdir(parents=True, exist_ok=True)
    metadata = MetaData()
    customers = Table(
        "customers", metadata,
        Column("customerID", String, primary_key=True),
        *[Column(name, Integer if name in {"SeniorCitizen", "tenure"}
                 else Float if name in NUMERIC else String) for name in FEATURES],
        Column("Churn", String, nullable=False),
    )
    engine = create_engine(URL.create("sqlite", database=str(database.resolve())))
    try:
        metadata.create_all(engine)
        with engine.begin() as connection:
            connection.execute(delete(customers))
            connection.execute(insert(customers), rows)
    finally:
        engine.dispose()


def train_model(database: Path, output: Path) -> dict:
    """Train with stratified CV on training data; evaluate once on held-out data."""
    engine = create_engine(URL.create("sqlite", database=str(database.resolve())))
    try:
        with engine.connect() as connection:
            data = pd.read_sql_table("customers", connection)
    finally:
        engine.dispose()
    X = data[FEATURES]
    y = data["Churn"].map({"No": 0, "Yes": 1})
    X_train, X_test, y_train, y_test, _, ids_test = train_test_split(
        X, y, data["customerID"], test_size=0.2, random_state=42, stratify=y
    )
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)
    ])
    pipeline = Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    search = GridSearchCV(
        pipeline, {"classifier__C": [0.1, 1.0, 10.0]},
        scoring="recall", cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        n_jobs=1, error_score="raise",
    )
    search.fit(X_train, y_train)
    prediction = search.predict(X_test)
    probability = search.predict_proba(X_test)[:, 1]
    training_prediction = search.predict(X_train)
    metrics = {
        "dataset": "OpenML 42178: telco-customer-churn",
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "best_params": search.best_params_,
        "cv_recall": float(search.best_score_),
        "train_recall": float(recall_score(y_train, training_prediction, zero_division=0)),
        "accuracy": float(accuracy_score(y_test, prediction)),
        "precision": float(precision_score(y_test, prediction, zero_division=0)),
        "recall": float(recall_score(y_test, prediction, zero_division=0)),
        "f1": float(f1_score(y_test, prediction, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, prediction, labels=[0, 1]).tolist(),
    }
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, output / "model.joblib")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame({
        "customerID": ids_test.to_numpy(), "actual": y_test.to_numpy(),
        "predicted": prediction, "probability": probability,
    }).to_csv(output / "test_predictions.csv", index=False)
    return metrics


def run_pipeline(root: Path) -> dict:
    """Execute the complete pipeline relative to the given project root."""
    root = Path(root)
    load_dotenv(root / ".env", override=False)
    output = root / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    status = output / "run_status.json"
    status.write_text('{"status": "running"}\n', encoding="utf-8")
    try:
        raw = fetch_dataset()
        rows = prepare_data(raw)
        database = root / "data" / "telco.db"
        persist_customers(rows, database)
        metrics = train_model(database, output)
        status.write_text(json.dumps({
            "status": "complete", "source_sha256": hashlib.sha256(raw).hexdigest()
        }, indent=2) + "\n", encoding="utf-8")
        return metrics
    except Exception:
        status.write_text('{"status": "failed"}\n', encoding="utf-8")
        raise
