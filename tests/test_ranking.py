import math

import pytest

from jmi.ranking.matcher import role_compatibility
from jmi.ranking.metrics import ndcg_at_k, precision_at_k, recall_at_k


def test_precision_recall():
    ranked = ["a", "b", "c", "d"]
    rel = {"a": 2, "c": 1, "x": 1}
    assert precision_at_k(ranked, rel, 2) == 0.5
    assert recall_at_k(ranked, rel, 4) == pytest.approx(2 / 3)


def test_ndcg_perfect_and_reversed():
    rel = {"a": 2, "b": 1, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], rel, 3) == 1.0
    worst = ndcg_at_k(["c", "b", "a"], rel, 3)
    assert 0 < worst < 1
    expected = (1 / math.log2(3) + 3 / 2) / (3 + 1 / math.log2(3))
    assert worst == pytest.approx(expected)


def test_role_compatibility():
    assert role_compatibility("Data Scientist", "Mid", "Data Scientist", "Mid") == 1.0
    assert role_compatibility("ML Engineer", "Mid", "Data Scientist", "Mid") == 0.5
    assert role_compatibility("Data Engineer", "Mid", "BI Analyst", "Mid") == 0.0
    assert role_compatibility("Data Scientist", "Lead", "Data Scientist", "Junior") == 0.25
