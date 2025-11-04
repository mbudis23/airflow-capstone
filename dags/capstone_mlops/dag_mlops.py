from datetime import datetime, timedelta
from airflow import DAG

from capstone_mlops.dependencies.env_loader import load_postgre_uri
from capstone_mlops.dependencies.check_connection import check_connection
from capstone_mlops.dependencies.fetch_clean_data import fetch_clean_data
from capstone_mlops.dependencies.train_and_store import train_and_store

DEFAULT_ARGS = {
    "owner": "mbudis23",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

POSTGRE_URI = load_postgre_uri()

with DAG(
    dag_id="mlops_isolation_forest",
    default_args=DEFAULT_ARGS,
    description="Train Isolation Forest per cow using PostgreSQL data",
    schedule_interval="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["mlops", "isolation-forest"],
) as dag:

    conn_ok = check_connection(POSTGRE_URI)
    data = fetch_clean_data(POSTGRE_URI)
    train = train_and_store(data, POSTGRE_URI)

    conn_ok >> data >> train
