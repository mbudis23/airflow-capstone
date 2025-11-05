# dags/capstone_mlops/dependencies/isolation_forest.py
import math
import random
import numpy as np
from typing import List, Optional


# === Utility: Average Path Length ===
def _average_path_length(n):
    """Rata-rata panjang path untuk iTree dengan n sampel."""
    if n <= 1:
        return 0.0
    return 2.0 * (math.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n)


# === Node Struktur Pohon ===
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


# === Tree ===
class IsolationTree:
    def __init__(self, max_depth: int, seed: Optional[int] = None):
        self.max_depth = max_depth
        self.root = None
        if seed is not None:
            random.seed(seed)

    def fit(self, X: np.ndarray):
        self.root = self._fit_recursive(X, 0)

    def _fit_recursive(self, X, depth: int):
        n_samples, n_features = X.shape
        if n_samples <= 1 or depth >= self.max_depth:
            return IsolationNode(size=n_samples, depth=depth, is_external=True)

        # Pilih atribut acak dan nilai split acak
        split_attr = random.randint(0, n_features - 1)
        x_col = X[:, split_attr]
        x_min, x_max = x_col.min(), x_col.max()
        if x_min == x_max:
            return IsolationNode(size=n_samples, depth=depth, is_external=True)

        split_value = random.uniform(x_min, x_max)
        left_mask = x_col < split_value
        right_mask = ~left_mask

        if not left_mask.any() or not right_mask.any():
            return IsolationNode(size=n_samples, depth=depth, is_external=True)

        left = self._fit_recursive(X[left_mask], depth + 1)
        right = self._fit_recursive(X[right_mask], depth + 1)
        return IsolationNode(split_attr, split_value, left, right, n_samples, depth, False)

    def path_length(self, x: np.ndarray) -> float:
        return self._path_length_recursive(self.root, x)

    def _path_length_recursive(self, node: IsolationNode, x: np.ndarray) -> float:
        if node.is_external:
            return node.depth + _average_path_length(node.size)
        if x[node.split_attr] < node.split_value:
            return self._path_length_recursive(node.left, x)
        return self._path_length_recursive(node.right, x)


# === Forest ===
class IsolationForest:
    def __init__(self, n_estimators=100, max_samples="auto", contamination="auto", seed=None):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.seed = seed
        self.trees = []
        self._max_samples = None
        self._offset = -0.5  # default sklearn-like offset

    def fit(self, X: List[List[float]]):
        X = np.array(X, dtype=float)
        n_samples = X.shape[0]

        # max_samples seperti sklearn
        if isinstance(self.max_samples, str) and self.max_samples == "auto":
            self._max_samples = min(256, n_samples)
        elif isinstance(self.max_samples, int):
            self._max_samples = min(self.max_samples, n_samples)
        elif isinstance(self.max_samples, float):
            self._max_samples = int(self.max_samples * n_samples)
        else:
            raise ValueError("Invalid max_samples type")

        self.max_depth = math.ceil(math.log2(max(self._max_samples, 2)))

        random_state = random.Random(self.seed)
        self.trees = []

        for i in range(self.n_estimators):
            # Sampling dengan atau tanpa replacement
            if self._max_samples < n_samples:
                indices = random_state.sample(range(n_samples), self._max_samples)
            else:
                indices = [random_state.choice(range(n_samples)) for _ in range(self._max_samples)]
            X_subset = X[indices]

            tree = IsolationTree(self.max_depth, seed=(self.seed + i) if self.seed else None)
            tree.fit(X_subset)
            self.trees.append(tree)

        return self

    def _path_length(self, X: np.ndarray) -> np.ndarray:
        """Hitung rata-rata panjang path untuk semua sample."""
        paths = np.zeros(X.shape[0])
        for tree in self.trees:
            paths += np.array([tree.path_length(x) for x in X])
        return paths / len(self.trees)

    def score_samples(self, X: List[List[float]]) -> np.ndarray:
        """Skor negatif (semakin rendah berarti semakin abnormal)."""
        X = np.array(X, dtype=float)
        paths = self._path_length(X)
        c = _average_path_length(self._max_samples)
        scores = - (2 ** (-paths / c))  # dibalik karena sklearn gunakan negatif
        return scores

    def decision_function(self, X: List[List[float]]) -> np.ndarray:
        """Fungsi keputusan (0 = threshold, <0 = outlier, >0 = inlier)."""
        return self.score_samples(X) - self._offset

    def predict(self, X: List[List[float]]) -> np.ndarray:
        """Keluaran mirip sklearn: 1=inlier, -1=outlier."""
        decision = self.decision_function(X)
        preds = np.ones_like(decision, dtype=int)
        preds[decision < 0] = -1
        return preds

    def anomaly_score(self, x: List[float]) -> float:
        """Versi tunggal — nilai probabilitas anomali (lebih tinggi = lebih abnormal)."""
        X = np.array([x], dtype=float)
        paths = self._path_length(X)
        c = _average_path_length(self._max_samples)
        return float(2 ** (-paths[0] / c))
