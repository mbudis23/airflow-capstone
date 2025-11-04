# dags/capstone_mlops/dependencies/train_and_store.py
import psycopg2
import pickle
from datetime import datetime
from typing import Dict, Any, List
from airflow.decorators import task
from capstone_mlops.dependencies.isolation_forest import IsolationForest

@task()
def train_and_store(data: List[Dict[str, Any]], postgre_uri: str):
    conn = psycopg2.connect(postgre_uri)
    cur = conn.cursor()
    grouped = {}
    for r in data:
        grouped.setdefault(r["cow_id"], []).append([r["eat_speed"], r["temperature"]])

    report = {}
    for cow_id, X in grouped.items():
        if len(X) < 2:
            report[cow_id] = 0
            continue
        forest = IsolationForest(n_trees=100, sample_size=min(256, len(X)), seed=42)
        forest.fit(X)
        blob = pickle.dumps({
            "model_type": "isolation_forest_from_scratch",
            "cow_id": cow_id,
            "trained_at": datetime.utcnow().isoformat(),
            "forest": forest
        })
        cur.execute("DELETE FROM analytics.ai_model WHERE cow_id = %s;", (cow_id,))
        cur.execute("INSERT INTO analytics.ai_model (cow_id, model) VALUES (%s, %s);", (cow_id, blob))
        conn.commit()
        report[cow_id] = len(X)

    cur.close()
    conn.close()
    return report
