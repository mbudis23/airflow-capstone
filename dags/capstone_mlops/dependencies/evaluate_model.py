# dags/capstone_mlops/dependencies/evaluate_model.py
import psycopg2
import pickle
import numpy as np
import pandas as pd
from airflow.decorators import task
from capstone_mlops.dependencies.feature_engineering import add_temporal_features

def silhouette_score_from_scratch(X: np.ndarray, labels: np.ndarray) -> float:
    if X.shape[0] <= 1:
        return 0.0
    unique_labels = np.unique(labels)
    if unique_labels.shape[0] < 2:
        return 0.0
    n = X.shape[0]
    diff = X[:, None, :] - X[None, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))
    silhouettes = np.zeros(n, dtype=float)
    for i in range(n):
        label_i = labels[i]
        same_mask = (labels == label_i)
        same_mask[i] = False
        same_idx = np.where(same_mask)[0]
        a_i = np.mean(dist_matrix[i, same_idx]) if same_idx.size > 0 else 0.0
        b_i = np.inf
        for label in unique_labels:
            if label == label_i:
                continue
            other_idx = np.where(labels == label)[0]
            if other_idx.size == 0:
                continue
            mean_dist = np.mean(dist_matrix[i, other_idx])
            if mean_dist < b_i:
                b_i = mean_dist
        denom = max(a_i, b_i)
        s_i = (b_i - a_i) / denom if denom != 0 else 0.0
        silhouettes[i] = s_i
    return float(np.mean(silhouettes))

@task()
def evaluate_model(postgre_uri: str, anomaly_percentile: float = 95.0, silhouette_threshold: float = 0.25):
    conn = psycopg2.connect(postgre_uri)
    cur = conn.cursor()
    cur.execute("SELECT cow_id, model FROM analytics.ai_model;")
    models = cur.fetchall()
    evaluation_report = {}
    for cow_id, model_blob in models:
        try:
            model_data = pickle.loads(model_blob)
        except Exception:
            continue
        forest = model_data.get("forest")
        if forest is None:
            continue
        cur.execute("""
            SELECT time_generated, cow_id, eat_speed, temperature
            FROM analytics.clean_data
            WHERE cow_id = %s;
        """, (cow_id,))
        rows = cur.fetchall()
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=["time_generated", "cow_id", "eat_speed", "temperature"])
        df = add_temporal_features(df)
        X = df.drop(columns=["time_generated", "cow_id"]).to_numpy(dtype=float)
        if X.shape[0] < 2:
            evaluation_report[cow_id] = {"silhouette_score": 0.0, "retrain_needed": False, "n_samples": int(X.shape[0])}
            continue
        scores = np.array([forest.anomaly_score(x.tolist()) for x in X], dtype=float)
        threshold = np.percentile(scores, float(anomaly_percentile))
        labels = (scores > threshold).astype(int)
        try:
            sil_score = silhouette_score_from_scratch(X, labels)
        except Exception:
            sil_score = 0.0
        retrain_needed = bool(sil_score < float(silhouette_threshold))
        try:
            cur.execute("""
                INSERT INTO analytics.model_evaluation (cow_id, silhouette_score)
                VALUES (%s, %s);
            """, (cow_id, sil_score))
            conn.commit()
        except Exception:
            conn.rollback()
        evaluation_report[cow_id] = {
            "silhouette_score": round(float(sil_score), 6),
            "retrain_needed": retrain_needed,
            "n_samples": int(X.shape[0])
        }
    cur.close()
    conn.close()
    return evaluation_report
