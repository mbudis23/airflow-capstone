# dags/capstone_predict/dag_predict.py
from datetime import datetime, timedelta
from airflow import DAG
from airflow.decorators import task
import psycopg2
import pickle
import pandas as pd
import numpy as np
from capstone_mlops.dependencies.env_loader import load_postgre_uri
from capstone_mlops.dependencies.check_connection import check_connection
from capstone_mlops.dependencies.feature_engineering import add_temporal_features

DEFAULT_ARGS = {
    "owner": "mbudis23",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

POSTGRE_URI = load_postgre_uri()

@task()
def fetch_latest_clean_data(postgre_uri: str):
    conn = psycopg2.connect(postgre_uri)
    cur = conn.cursor()
    cur.execute("""
        SELECT time_generated, cow_id, eat_speed, temperature
        FROM analytics.clean_data
        WHERE eat_speed IS NOT NULL AND temperature IS NOT NULL;
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()

    if not rows:
        return []

    df = pd.DataFrame(rows, columns=["time_generated", "cow_id", "eat_speed", "temperature"])
    df = add_temporal_features(df)
    df["time_generated"] = df["time_generated"].astype(str)
    return df.to_dict(orient="records")

@task()
def predict_anomaly_score(data, postgre_uri: str):
    if not data:
        return "No data available for prediction"

    conn = psycopg2.connect(postgre_uri)
    cur = conn.cursor()
    df = pd.DataFrame(data)
    unique_cows = df["cow_id"].unique()
    results = {}

    for cow_id in unique_cows:
        cur.execute("SELECT model FROM analytics.ai_model WHERE cow_id = %s;", (cow_id,))
        model_row = cur.fetchone()
        if not model_row:
            continue

        try:
            model_data = pickle.loads(model_row[0])
            forest = model_data.get("forest")
        except Exception:
            continue

        cow_df = df[df["cow_id"] == cow_id]
        X = cow_df.drop(columns=["cow_id", "time_generated"]).to_numpy(dtype=float)
        if X.shape[0] == 0:
            continue

        scores = np.array([forest.anomaly_score(x.tolist()) for x in X], dtype=float)
        cow_df["anomaly_score"] = scores

        for _, row in cow_df.iterrows():
            cur.execute("""
                UPDATE analytics.clean_data
                SET anomaly_score = %s
                WHERE cow_id = %s AND time_generated = %s;
            """, (float(row["anomaly_score"]), row["cow_id"], row["time_generated"]))
        conn.commit()
        results[cow_id] = float(np.mean(scores))

    cur.close()
    conn.close()
    return results

with DAG(
    dag_id="predict_anomaly_score_pipeline",
    description="Pipeline untuk melakukan prediksi anomaly score menggunakan Isolation Forest yang telah dilatih",
    default_args=DEFAULT_ARGS,
    schedule_interval="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["mlops", "isolation-forest", "prediction"],
) as dag:

    conn_ok = check_connection(POSTGRE_URI)
    data = fetch_latest_clean_data(POSTGRE_URI)
    predict = predict_anomaly_score(data, POSTGRE_URI)

    conn_ok >> data >> predict
