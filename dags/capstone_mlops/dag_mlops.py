# dags/capstone_mlops/dag_mlops.py
from datetime import datetime, timedelta
from airflow import DAG
from airflow.decorators import task

# Import semua fungsi dependensi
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

# Load URI Postgre dari .env
POSTGRE_URI = load_postgre_uri()

# Definisikan DAG utama
with DAG(
    dag_id="mlops_isolation_forest_pipeline",
    description="Full MLOps pipeline: Train and evaluate Isolation Forest per cow using Silhouette Score",
    default_args=DEFAULT_ARGS,
    schedule_interval="@daily",  # bisa diganti dengan None untuk manual trigger
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["mlops", "isolation-forest", "silhouette"],
) as dag:

    # 1️⃣ Cek konektivitas database PostgreSQL
    conn_ok = check_connection(POSTGRE_URI)

    # 2️⃣ Ambil data bersih dari tabel analytics.clean_data
    data = fetch_clean_data(POSTGRE_URI)

    # 3️⃣ Latih model Isolation Forest per sapi dan simpan ke tabel analytics.ai_model
    train = train_and_store(data, POSTGRE_URI)

    # 4️⃣ Evaluasi model menggunakan Silhouette Score (from scratch)
    evaluate = evaluate_model(POSTGRE_URI)

    # Urutan eksekusi task
    conn_ok >> data >> train >> evaluate
