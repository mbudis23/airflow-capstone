# dags/capstone_mlops/dependencies/isolation_forest.py
import math
import random
from typing import List, Optional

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


def c_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    H = sum(1.0 / i for i in range(1, n))
    return 2 * H - (2 * (n - 1) / n)


class IsolationTree:
    def __init__(self, max_depth: int, seed: Optional[int] = None):
        self.max_depth = max_depth
        self.root = None
        if seed is not None:
            random.seed(seed)

    def fit(self, X: List[List[float]]):
        self.root = self._fit_recursive(X, 0)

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
            vmin, vmax = min(values), max(values)
            if vmax > vmin:
                split_attr = a
                split_value = random.uniform(vmin, vmax)
                break
        if split_attr is None:
            return IsolationNode(size=len(X), depth=depth, is_external=True)
        left_X = [r for r in X if r[split_attr] < split_value]
        right_X = [r for r in X if r[split_attr] >= split_value]
        if not left_X or not right_X:
            return IsolationNode(size=len(X), depth=depth, is_external=True)
        left = self._fit_recursive(left_X, depth + 1)
        right = self._fit_recursive(right_X, depth + 1)
        return IsolationNode(split_attr, split_value, left, right, len(X), depth, False)

    def path_length(self, x: List[float]) -> float:
        return self._path_length_recursive(self.root, x)

    def _path_length_recursive(self, node: IsolationNode, x: List[float]) -> float:
        if node.is_external:
            return node.depth + c_factor(node.size)
        if x[node.split_attr] < node.split_value:
            return self._path_length_recursive(node.left, x)
        return self._path_length_recursive(node.right, x)


class IsolationForest:
    def __init__(self, n_trees=100, sample_size=256, seed=None):
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.trees = []
        self.seed = seed

    def fit(self, X: List[List[float]]):
        n = len(X)
        max_depth = math.ceil(math.log2(self.sample_size)) + 1
        for i in range(self.n_trees):
            if self.sample_size <= n:
                sample = random.sample(X, self.sample_size)
            else:
                sample = [random.choice(X) for _ in range(self.sample_size)]
            tree = IsolationTree(max_depth, seed=(self.seed + i) if self.seed else None)
            tree.fit(sample)
            self.trees.append(tree)

    def anomaly_score(self, x: List[float]) -> float:
        path_lengths = [t.path_length(x) for t in self.trees]
        avg_pl = sum(path_lengths) / len(path_lengths)
        cn = c_factor(self.sample_size)
        return 2 ** (-avg_pl / cn)
