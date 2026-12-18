"""Store the exact fitted classifier splits without loading sklearn at runtime."""
import hashlib
import os
from pathlib import Path
import numpy as np


class Forest:
    def __init__(self, path, digest):
        with np.load(path, allow_pickle=False) as data:
            if str(data["digest"]) != digest:
                raise ValueError("Palm cache mismatch")
            self.cutoff = float(data["cutoff"])
            self.nodes, self.roots = data["nodes"], data["roots"]

    def predict_proba(self, rows):
        scores = []
        for row in np.asarray(rows, dtype=np.float32):
            total = 0.0
            for root in self.roots:
                i = int(root)
                while self.nodes[i, 0] >= 0:
                    a, b, feature, split, _ = self.nodes[i]
                    i = int(a if float(row[int(feature)]) <= split else b)
                total += self.nodes[i, 4]
            p = total / len(self.roots)
            scores.append([1-p, p])
        return np.array(scores)


if __name__ == "__main__":
    import joblib
    source = Path("greetings/pose.joblib")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != Path("greetings/pose.sha256").read_text().strip():
        raise ValueError("Palm checkpoint integrity")
    model, cutoff = joblib.load(source)
    assert list(model.classes_) == [0, 1]
    nodes, roots = [], []
    for estimator in model.estimators_:
        tree = estimator.tree_
        offset = len(nodes)
        roots.append(offset)
        for i, (a, b) in enumerate(zip(tree.children_left, tree.children_right)):
            v = tree.value[i, 0]
            nodes.append([offset+a if a>=0 else -1, offset+b if b>=0 else -1,
                          tree.feature[i], tree.threshold[i], v[1]/v.sum()])
    path = os.environ["PALM_CACHE"]
    np.savez(path, digest=digest, nodes=nodes, roots=roots, cutoff=cutoff)
    x = np.random.default_rng(42).normal(size=(512, model.n_features_in_))
    np.testing.assert_allclose(model.predict_proba(x), Forest(path, digest).predict_proba(x), atol=1e-12)
    print("512 palm probability comparisons passed")
