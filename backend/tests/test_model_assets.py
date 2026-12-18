"""Verify the release artifacts independently of private recordings."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from net import restore
from vision import encode


@pytest.mark.parametrize("model,checksum", [
    ("models/springbridge_final.pt", "models/sha256.txt"),
    ("greetings/router.pt", "greetings/sha256.txt"),
    ("greetings/pose.joblib", "greetings/pose.sha256"),
])
def test_release_checksum(model, checksum):
    assert hashlib.sha256(Path(model).read_bytes()).hexdigest() == Path(checksum).read_text().strip()


def test_model_metadata():
    model, state = restore("cpu")
    labels = json.loads(Path("models/labels.json").read_text())
    config = json.loads(Path("models/config.json").read_text())
    assert state["labels"] == labels
    assert model.head[-1].out_features == len(set(labels)) == 22
    assert state["frames"] == config["shape"][0] == 24
    for key in ("threshold", "min_hand", "mean", "std"):
        np.testing.assert_allclose(state[key], config[key])


def test_missing_landmarks():
    features, coverage = encode(np.zeros((16, 52, 2), dtype=np.float32), 24)
    assert features.shape == (24, 52, 5)
    assert not features.any() and coverage == 0
