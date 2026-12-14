import numpy as np
import pyarrow.parquet as pq
import pytest
from scipy.sparse import csr_matrix

from place_recommender.evaluation import metrics
from place_recommender.models import Index, Ranking, row_cosine
from place_recommender.ranking import rank, reciprocal_ranks


def test_sparse_cosine():
    matrix = csr_matrix([[1, 0], [0.6, 0.8], [0, 1]])
    result = row_cosine(matrix, csr_matrix([[1, 0]]))
    np.testing.assert_allclose(result, [1, 0.6, 0])


def test_weighted_rrf_ignores_ineligible_and_orders_ties():
    result = reciprocal_ranks(np.array([0.5, 0.8, 0.8, 0]), np.array([True, True, True, False]), 20)
    np.testing.assert_allclose(result, [1 / 23, 1 / 21, 1 / 22, 0])


def test_word_ranks_relevance_and_explains(index):
    results = rank(index, Ranking(), "sandy shore", mode="word")
    assert [row["id"] for row in results] == ["Q1"]
    assert results[0]["evidence"]["matched_words"] == ["sandy", "shore"]


def test_state_and_category_applied_before_ranking(index):
    results = rank(index, Ranking(), "museum gallery", state="goa", category="museum")
    assert [row["id"] for row in results] == ["Q3"]
    assert rank(index, Ranking(), "sand", state="Delhi") == []


def test_empty_browse_and_no_duplicates(index):
    rows = rank(index, Ranking(), "  ", state="Goa")
    assert [row["id"] for row in rows] == ["Q3", "Q1"]
    assert all(row["score"] is None and row["evidence"]["browse"] for row in rows)


def test_oov_does_not_add_random_destinations(index):
    assert rank(index, Ranking(), "qzxqzxqzx") == []


@pytest.mark.parametrize("kwargs", [{"limit": 0}, {"limit": True}, {"mode": "semantic"}])
def test_invalid_requests(index, kwargs):
    with pytest.raises(ValueError):
        rank(index, Ranking(), "coast", **kwargs)


def test_cluster_matches_nearest_center(index):
    query = "mountain"
    dense = index.vectorizers["legacy"].transform([query]).toarray()[0]
    expected = np.argmin(np.sum((index.centers - dense) ** 2, axis=1))
    assert index.cluster(query) == expected


def test_missing_artifact(paths):
    catalogue, artifact = paths
    with pytest.raises(FileNotFoundError, match="place train"):
        Index(catalogue, artifact.with_name("missing.npz"))


def test_artifact_rejects_other_catalogue(paths):
    catalogue, artifact = paths
    changed = catalogue.with_name("other.parquet")
    pq.write_table(pq.read_table(catalogue).slice(0, 2), changed)
    with pytest.raises(ValueError, match="does not match"):
        Index(changed, artifact)


def test_offline_metrics():
    result = metrics(["a", "c", "b"], {"a": 1, "b": 2, "d": 1}, 3)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["mrr"] == 1
    assert result["ndcg"] == pytest.approx(2.5 / (3 + 1 / np.log2(3) + 0.5))


def test_punctuation_only_is_not_browse(index):
    assert rank(index, Ranking(), "?!", mode="legacy") == []


def test_hybrid_uses_both_rankers_and_respects_filters(index, monkeypatch):
    index.embeddings = np.zeros((len(index.rows), 384))
    original = index.scores

    def scores(mode, query, indices):
        if mode == "semantic":
            assert indices.tolist() == [0, 2]
            return np.array([0.35, 0.6])
        return original(mode, query, indices)

    monkeypatch.setattr(index, "scores", scores)
    ranking = Ranking(hybrid_lexical_weight=0.25)
    rows = rank(index, ranking, "coastal gallery", state="Goa", mode="hybrid", limit=2)
    assert [row["id"] for row in rows] == ["Q3", "Q1"]
    assert rows[0]["score"] == 1.0
    assert rows[1]["score"] == pytest.approx(0.75 * 21 / 22, abs=1e-6)


def test_artifact_rejects_stale_training_seed(paths):
    with pytest.raises(ValueError, match="Artifact seed"):
        Index(*paths, expected_seed=5)
