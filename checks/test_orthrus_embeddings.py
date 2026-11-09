"""Frozen-vocabulary compatibility against the pinned author's embedding math."""

import ast
from pathlib import Path
from types import SimpleNamespace

from gensim.models import KeyedVectors
import numpy as np
import pytest

from baseline.backends.orthrus import frozen_word_vectors


def test_known_tokens_match_author_and_unknown_tokens_remain_finite(monkeypatch):
    path = (
        Path(__file__).resolve().parents[1]
        / "baseline/orthrus/src/edge_featurization/embed_edges_feature_word2vec.py"
    )
    source = ast.parse(path.read_text())
    selected = ast.Module(
        body=[
            node
            for node in source.body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"cal_word_weight", "get_indexid2vec"}
        ],
        type_ignores=[],
    )
    vectors = KeyedVectors(2)
    vectors.add_vectors(
        ["known", "other"], np.array([[1, 2], [3, 1]], dtype=np.float32)
    )
    model = SimpleNamespace(wv=vectors, vector_size=2)
    loader = lambda _: model
    monkeypatch.setattr("baseline.backends.orthrus.Word2Vec.load", loader)
    namespace = dict(
        np=np,
        Word2Vec=SimpleNamespace(load=loader),
        log=lambda *_: None,
        tokenize_subject=str.split,
        tokenize_file=str.split,
        tokenize_netflow=str.split,
    )
    exec(compile(selected, str(path), "exec"), namespace)
    native = SimpleNamespace(**namespace)
    known = {0: ["subject", "known other"]}
    expected = native.get_indexid2vec(known, "unused", False, 20)
    actual = frozen_word_vectors(known, "unused", False, 20, native=native)
    np.testing.assert_array_equal(actual[0], expected[0])
    missing = {
        1: ["file", "known unseen"],
        2: ["netflow", "unseen"],
        3: ["subject", ""],
    }
    with pytest.raises(KeyError):
        native.get_indexid2vec({1: missing[1]}, "unused", False, 20)
    actual = frozen_word_vectors(missing, "unused", False, 20, native=native)
    assert all(np.isfinite(value).all() for value in actual.values())
    np.testing.assert_allclose(actual[1], np.array([1, 2]) / np.sqrt(5))
    np.testing.assert_array_equal(actual[2], np.zeros(2))
    np.testing.assert_array_equal(actual[3], np.zeros(2))
