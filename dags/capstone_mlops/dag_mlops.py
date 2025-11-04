"""
DAG Airflow: Train Isolation Forest per cow (from scratch) using POSTGRE_URI from .env file.

Tables used:
- analytics.clean_data
- analytics.ai_model
"""

from __future__ import annotations
import os
import pickle
import math
import random
import psycopg2
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from dotenv import load_dotenv  # <-- load env support

from airflow import DAG
from airflow.decorators import task
from airflow.exceptions import AirflowSkipException


# --------- Load Environment Variables ----------
# Pastikan file .env ada di direktori airflow misal: /home/budi-setiawan/airflow/.env
load_dotenv(dotenv_path=os.path.expanduser("~/airflow/.env"))

POSTGRE_URI = os.getenv("POSTGRE_URI")
if not POSTGRE_URI:
    raise ValueError("Environment variable POSTGRE_URI not set or .env file not found")


# ---------- Default DAG Arguments ----------
DEFAULT_ARGS = {
    "owner": "mbudis23",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


# ---------- Isolation Forest Implementation (from scratch) ----------
class IsolationNode:
    def __init__(self, split_attr=None, split_value=None, left=None, right=None,
                 size=0, depth=0, is_external=False):
        self.split_attr = split_attr
        self.split_value = split_value
        self.left = left
        self.right = right
        self.size = size
        self.depth = depth
        self.is_external = is_external


class IsolationTree:
    def __init__(self, max_depth: int, seed: Optional[int] = None):
        self.max_depth = max_depth
        self.root = None
        if seed is not None:
            random.seed(seed)

    def fit(self, X: List[List[float]]):
        self.root = self._fit_recursive(X, depth=0)

    def _fit_recursive(self, X, depth: int):
        if len(X) <= 1 or depth >= self.max_depth:
            return IsolationNode(size=len(X), depth=depth, is_external=True)
        n_features = len(X[0])
        attrs = list(range(n_features))
        random.shuffle(attrs)
        split_attr = None
        split_value = None
        for a in attrs:
            values = [row[a] for row in X]
            if not values:
                continue
            vmin, vmax = min(values), max(values)
            if vmax > vmin:
                split_attr = a
                split_value = random.uniform(vmin, vmax)
                break
        if split_attr is None:
            return IsolationNode(size=len(X), depth=depth, is_external=True)
        left_X = [r for r in X if r[split_attr] < split_value]
        right_X = [r for r in X if r[split_attr] >= split_value]
        if len(left_X) == 0 or len(right_X) == 0:
            return IsolationNode(size=len(X), depth=depth, is_external=True)
        left = self._fit_recursive(left_X, depth + 1)
        right = self._fit_recursive(right_X, depth + 1)
        return IsolationNode(split_attr=split_attr, split_value=split_value,
                             left=left, right=right, size=len(X), depth=depth, is_external=False)

    def path_length(self, x: List[float]) -> float:
        return self._path_length_recursive(self.root, x)

    def _path_length_recursive(self, node: IsolationNode, x: List[float]) -> float:
        if node.is_external:
            return node.depth + c_factor(node.size)
        attr = node.split_attr
        if x[attr] < node.split_value:
            return self._path_length_recursive(node.left, x)
        else:
            return self._path_length_recursive(node.right, x)


class IsolationForest:
    def __init__(self, n_trees=100, sample_size=256, seed=None):
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.trees: List[IsolationTree] = []
        self.seed = seed

    def fit(self, X: List[List[float]]):
        n = len(X)
        max_depth = math.ceil(math.log2(self.sample_size)) + 1
        for i in range(self.n_trees):
            if self.sample_size <= n:
                sample = random.sample(X, self.sample_size)
            else:
                sample = [random.choice(X) for _ in range(self.sample_size)]
            tree = IsolationTree(max_depth=max_depth, seed=(self.seed + i) if self.seed else None)
            tree.fit(sample)
            self.trees.append(tree)

    def anomaly_score(self, x: List[float]) -> float:
        path_lengths = [tree.path_length(x) for tree in self.trees]
        avg_pl = sum(path_lengths) / len(path_lengths)
        cn = c_factor(self.sample_size)
        return 2 ** (-avg_pl / cn)


def c_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    H = sum(1.0 / i for i in range(1, n))
    return 2 * H - (2 * (n - 1) / n)


# ---------- DAG Definition ----------
with DAG(
    dag_id="mlops_isolation_forest",
    default_args=DEFAULT_ARGS,
    description="Train Isolation Forest per cow using Postgres URI from .env",
    schedule_interval="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["mlops", "isolation-forest"],
) as dag:

    @task()
    def check_connection():
        conn = psycopg2.connect(POSTGRE_URI)
        cur = conn.cursor()
        cur.execute("SELECT 1;")
        cur.close()
        conn.close()
        return "PostgreSQL connection successful"

    @task()
    def fetch_clean_data() -> List[Dict[str, Any]]:
        conn = psycopg2.connect(POSTGRE_URI)
        cur = conn.cursor()
        cur.execute("""
            SELECT cow_id, eat_speed, temperature
            FROM analytics.clean_data
            WHERE eat_speed IS NOT NULL AND temperature IS NOT NULL;
        """)
        rows = cur.fetchall()
        cur.close()
        conn.close()
        if not rows:
            raise AirflowSkipException("No data found in analytics.clean_data")
        data = [{"cow_id": r[0], "eat_speed": r[1], "temperature": r[2]} for r in rows]
        return data

    @task()
    def train_and_store(data: List[Dict[str, Any]]) -> Dict[str, int]:
        conn = psycopg2.connect(POSTGRE_URI)
        cur = conn.cursor()

        # Group by cow_id
        grouped: Dict[str, List[List[float]]] = {}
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

    # DAG dependencies
    data = fetch_clean_data()
    check_connection() >> data >> train_and_store(data)
