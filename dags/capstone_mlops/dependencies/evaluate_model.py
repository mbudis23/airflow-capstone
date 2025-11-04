# dags/capstone_mlops/dependencies/evaluate_model.py
import psycopg2
import pickle
import numpy as np
from airflow.decorators import task

def silhouette_score_from_scratch(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute silhouette score from scratch.
    X: (n_samples, n_features)
    labels: (n_samples,) integer cluster labels (>=0)
    Returns mean silhouette score (float). If cannot compute (e.g., only one cluster), returns 0.0.
    """
    # Basic checks
    if X.shape[0] <= 1:
        return 0.0
    unique_labels = np.unique(labels)
    if unique_labels.shape[0] < 2:
        return 0.0

    n = X.shape[0]
    # Precompute pairwise distances (Euclidean)
    # Using broadcasting for speed: (n,1,d) - (1,n,d) -> (n,n,d), then norm over axis=2
    diff = X[:, None, :] - X[None, :, :]  # shape (n, n, d)
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))  # shape (n, n)
    # For each sample i, compute a(i) and b(i)
    silhouettes = np.zeros(n, dtype=float)

    for i in range(n):
        label_i = labels[i]
        # indices in same cluster (excluding i)
        same_mask = (labels == label_i)
        same_mask[i] = False
        same_idx = np.where(same_mask)[0]

        # a(i): mean distance to other points in same cluster
        if same_idx.size == 0:
            a_i = 0.0  # define as 0 when the point is the only member
        else:
            a_i = np.mean(dist_matrix[i, same_idx])

        # b(i): minimum mean distance to points in other clusters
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

        # compute s(i)
        denom = max(a_i, b_i)
        if denom == 0:
            s_i = 0.0
        else:
            s_i = (b_i - a_i) / denom
        silhouettes[i] = s_i

    # return mean silhouette
    return float(np.mean(silhouettes))


@task()
def evaluate_model(postgre_uri: str, anomaly_percentile: float = 95.0, silhouette_threshold: float = 0.25):
    """
    Evaluate all stored models in analytics.ai_model using silhouette score computed from scratch.

    - Loads each model, fetches corresponding clean_data
    - Computes anomaly scores with the IsolationForest model
    - Assigns labels via percentile threshold on anomaly scores (default top 5% anomalous)
    - Computes silhouette_score_from_scratch on X and labels
    - Determines retrain_needed if silhouette_score < silhouette_threshold

    Returns a dict report: {cow_id: {"silhouette_score": ..., "retrain_needed": ...}, ...}
    """
    conn = psycopg2.connect(postgre_uri)
    cur = conn.cursor()
    cur.execute("SELECT cow_id, model FROM analytics.ai_model;")
    models = cur.fetchall()

    evaluation_report = {}

    for cow_id, model_blob in models:
        try:
            model_data = pickle.loads(model_blob)
        except Exception:
            # invalid model blob
            continue

        forest = model_data.get("forest")
        if forest is None:
            continue

        # fetch data for this cow
        cur.execute("""
            SELECT eat_speed, temperature
            FROM analytics.clean_data
            WHERE cow_id = %s;
        """, (cow_id,))
        rows = cur.fetchall()
        if not rows:
            continue

        X = np.array(rows, dtype=float)  # shape (n_samples, 2)
        if X.shape[0] < 2:
            # cannot compute silhouette with <2 samples
            evaluation_report[cow_id] = {"silhouette_score": 0.0, "retrain_needed": False, "n_samples": int(X.shape[0])}
            continue

        # compute anomaly scores using the model's anomaly_score method
        scores = np.array([forest.anomaly_score(x.tolist()) for x in X], dtype=float)

        # label assignment: top (100 - anomaly_percentile)% are anomalies
        pct = float(anomaly_percentile)
        threshold = np.percentile(scores, pct)
        labels = (scores > threshold).astype(int)  # 1 = anomaly, 0 = normal

        # compute silhouette score from scratch
        try:
            sil_score = silhouette_score_from_scratch(X, labels)
        except Exception:
            sil_score = 0.0

        retrain_needed = bool(sil_score < float(silhouette_threshold))

        # store evaluation result into analytics.model_evaluation table if exists
        try:
            cur.execute("""
                INSERT INTO analytics.model_evaluation (cow_id, mean_score, std_score, score_drift, psi, retrain_needed)
                VALUES (%s, %s, %s, %s, %s, %s);
            """, (cow_id, float(np.mean(scores)), float(np.std(scores)), 0.0, 0.0, retrain_needed))
            conn.commit()
        except Exception:
            # table might not exist or write failed — ignore DB write but keep report
            conn.rollback()

        evaluation_report[cow_id] = {
            "silhouette_score": round(float(sil_score), 6),
            "retrain_needed": retrain_needed,
            "n_samples": int(X.shape[0])
        }

    cur.close()
    conn.close()
    return evaluation_report
