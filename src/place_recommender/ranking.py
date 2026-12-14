"""Filter candidates before computing relevance and expose ranking evidence."""

import numpy as np

from .data import clean, name_key
from .models import Index, Ranking, document

MAX_QUERY = 300
MAX_RESULTS = 30


def reciprocal_ranks(scores: np.ndarray, eligible: np.ndarray, k: int) -> np.ndarray:
    ranks = np.zeros(len(scores))
    subset = np.flatnonzero(eligible)
    order = subset[np.argsort(-scores[subset], kind="stable")]
    ranks[order] = 1 / (k + np.arange(1, len(order) + 1))
    return ranks


def rank(
    index: Index,
    ranking: Ranking,
    query: str,
    *,
    state: str = "",
    category: str = "",
    limit: int = 5,
    mode: str = "lexical",
    locality: str = "",
) -> list[dict]:
    """Search a fixed catalogue. Blank queries browse alphabetically."""
    if not isinstance(query, str) or len(query) > MAX_QUERY:
        raise ValueError(f"Query must be text with at most {MAX_QUERY} characters")
    if mode not in index.modes:
        raise ValueError(f"Model is unavailable: {mode}")
    if type(limit) is not int or not 1 <= limit <= MAX_RESULTS:
        raise ValueError(f"Limit must be an integer from 1 to {MAX_RESULTS}")
    query = clean(query)
    state = clean(state).casefold()
    category = clean(category).casefold()
    locality = clean(locality).casefold()
    candidates = np.asarray(
        sorted(
            (
                i
                for i, row in enumerate(index.rows)
                if (not state or row["state"].casefold() == state)
                and (not category or category in row["categories"])
                and (not locality or row["locality"].casefold() == locality)
            ),
            key=lambda i: index.rows[i]["id"],
        ),
        dtype=int,
    )
    if not len(candidates) or (query and not any(char.isalnum() for char in query)):
        return []

    if not query:
        ordered = sorted(
            candidates, key=lambda i: (name_key(index.rows[i]["name"]), index.rows[i]["id"])
        )
        return [
            {**index.rows[i], "score": None, "evidence": {"browse": True}} for i in ordered[:limit]
        ]

    if mode == "legacy":
        cluster = index.cluster(query)
        group = (i for i in candidates if index.labels[i] == cluster)
        ordered = sorted(
            group, key=lambda i: (-(index.rows[i]["historical_rating"] or 0), index.rows[i]["id"])
        )
        return [
            {**index.rows[i], "score": None, "evidence": {"legacy_cluster": cluster}}
            for i in ordered[:limit]
        ]

    lexical = semantic = None
    if mode in {"word", "char", "lexical", "hybrid"}:
        if mode in {"word", "char"}:
            lexical = index.scores(mode, query, candidates)
        else:
            word = index.scores("word", query, candidates)
            char = index.scores("char", query, candidates)
            lexical = ranking.word_weight * word + (1 - ranking.word_weight) * char
    if mode in {"semantic", "hybrid"}:
        semantic = index.scores("semantic", query, candidates)

    lex_ok = (lexical > 0) & (lexical >= ranking.lexical_min) if lexical is not None else None
    sem_ok = (semantic > 0) & (semantic >= ranking.semantic_min) if semantic is not None else None
    if mode == "hybrid":
        weight = ranking.hybrid_lexical_weight
        eligible = ((weight > 0) & lex_ok) | ((weight < 1) & sem_ok)
        scores = (
            weight * reciprocal_ranks(lexical, lex_ok, ranking.rrf_k)
            + (1 - weight) * reciprocal_ranks(semantic, sem_ok, ranking.rrf_k)
        ) * (ranking.rrf_k + 1)
    elif mode == "semantic":
        eligible, scores = sem_ok, semantic.copy()
    else:
        eligible, scores = lex_ok, lexical.copy()

    if ranking.rating_weight:
        for slot, destination in enumerate(candidates):
            rating = index.rows[destination]["rating"]
            if rating is not None:
                scores[slot] += ranking.rating_weight * (rating - 1) / 4
    remaining = sorted(
        np.flatnonzero(eligible), key=lambda j: (-scores[j], index.rows[candidates[j]]["id"])
    )
    results = []
    seen_categories: set[str] = set()
    analyzer = index.vectorizers["word"].build_analyzer()
    query_words = {token for token in analyzer(query) if " " not in token}
    while remaining and len(results) < limit:
        if ranking.diversity_weight and seen_categories:
            remaining.sort(
                key=lambda j: (
                    -(
                        scores[j]
                        - ranking.diversity_weight
                        * bool(
                            seen_categories.intersection(index.rows[candidates[j]]["categories"])
                        )
                    )
                )
            )
        slot = remaining.pop(0)
        row = index.rows[candidates[slot]]
        seen_categories.update(row["categories"])
        evidence = {}
        if lexical is not None:
            evidence["lexical_cosine"] = round(float(lexical[slot]), 6)
            evidence["matched_words"] = sorted(query_words.intersection(analyzer(document(row))))[
                :8
            ]
        if semantic is not None:
            evidence["semantic_cosine"] = round(float(semantic[slot]), 6)
        if mode == "hybrid":
            evidence["ranking_method"] = "weighted reciprocal rank fusion"
        results.append({**row, "score": round(float(scores[slot]), 6), "evidence": evidence})
    return results
