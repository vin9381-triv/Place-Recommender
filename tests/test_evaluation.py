import pytest

from place_recommender.evaluation import intervals, metrics


def test_cutoff_metrics_with_missing_judgment():
    result = metrics(["unjudged", "partial", "direct"], {"partial": 1, "direct": 2}, 2)
    assert result == pytest.approx(
        {"precision": 0.5, "recall": 0.5, "mrr": 0.5, "ndcg": 0.17376534287144}
    )


def test_duplicate_results_cannot_inflate_recall():
    with pytest.raises(ValueError, match="unique ranked IDs"):
        metrics(["repeat", "repeat"], {"repeat": 2}, 2)


def test_paired_bootstrap_rejects_different_order():
    first = {"id": "a", "ndcg": 0.5}
    second = {"id": "b", "ndcg": 0.8}
    with pytest.raises(ValueError, match="same ordered queries"):
        intervals({"legacy": [first, second], "lexical": [second, first]}, seed=0)
