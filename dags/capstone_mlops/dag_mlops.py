# dags/capstone_mlops/dag_mlops.py
from datetime import datetime, timedelta
from airflow import DAG
from capstone_mlops.dependencies.env_loader import load_postgre_uri
from capstone_mlops.dependencies.check_connection import check_connection
from capstone_mlops.dependencies.fetch_clean_data import fetch_clean_data
from capstone_mlops.dependencies.train_and_store import train_and_store
from capstone_mlops.dependencies.evaluate_model import evaluate_model

DEFAULT_ARGS = {
    "owner": "mbudis23",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

POSTGRE_URI = load_postgre_uri()

with DAG(
    dag_id="mlops_isolation_forest_pipeline",
    description="Full MLOps pipeline with feature engineering (lag & moving average)",
    default_args=DEFAULT_ARGS,
    schedule_interval="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["mlops", "isolation-forest", "feature-engineering"],
) as dag:
    conn_ok = check_connection(POSTGRE_URI)
    data = fetch_clean_data(POSTGRE_URI)
    train = train_and_store(data, POSTGRE_URI)
    evaluate = evaluate_model(POSTGRE_URI)
    conn_ok >> data >> train >> evaluate
