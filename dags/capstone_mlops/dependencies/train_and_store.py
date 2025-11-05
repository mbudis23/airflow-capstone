# dags/capstone_mlops/dependencies/train_and_store.py
import psycopg2
import pickle
from datetime import datetime
from typing import Dict, Any, List
from airflow.decorators import task
from capstone_mlops.dependencies.isolation_forest import IsolationForest
import numpy as np

@task()
def train_and_store(data: List[Dict[str, Any]], postgre_uri: str):
    conn = psycopg2.connect(postgre_uri)
    cur = conn.cursor()

    # --- Grouping data per sapi (cow_id) ---
    grouped = {}
    for row in data:
        cow_id = row["cow_id"]
        features = [v for k, v in row.items() if k not in ["cow_id", "time_generated"]]
        grouped.setdefault(cow_id, []).append(features)

    report = {}

    # --- Latih model untuk setiap sapi ---
    for cow_id, X in grouped.items():
        if len(X) < 5:
            report[cow_id] = 0
            continue

        X = np.array(X, dtype=float)

        # --- Gunakan IsolationForest versi terbaru ---
        forest = IsolationForest(
            n_estimators=100,
            max_samples="auto",
            contamination="auto",
            seed=42
        )

        forest.fit(X)

        # --- Simpan model ke database ---
        blob = pickle.dumps({
            "model_type": "isolation_forest_v2",
            "cow_id": cow_id,
            "trained_at": datetime.utcnow().isoformat(),
            "n_features": X.shape[1],
            "forest": forest
        })

        cur.execute("DELETE FROM analytics.ai_model WHERE cow_id = %s;", (cow_id,))
        cur.execute(
            "INSERT INTO analytics.ai_model (cow_id, model) VALUES (%s, %s);",
            (cow_id, blob)
        )
        conn.commit()

        report[cow_id] = len(X)

    cur.close()
    conn.close()

    return report
