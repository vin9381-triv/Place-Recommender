"""Run validation-only selection and held-out ranking and systems measurements."""

import math
import platform
import resource
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import clean
from .io import event, read_json, sha256, write_json
from .models import Index, Ranking
from .ranking import MAX_RESULTS, rank


def metrics(ids: list[str], grades: dict[str, int], k: int) -> dict[str, float]:
    returned = ids[:k]
    if k < 1 or len(set(returned)) != len(returned):
        raise ValueError("Metrics require a positive cutoff and unique ranked IDs")
    gains = [grades.get(item, 0) for item in returned]
    ideal = sorted(grades.values(), reverse=True)[:k]
    hits = sum(grade > 0 for grade in gains)
    relevant = sum(grade > 0 for grade in grades.values())

    def dcg(values: list[int]) -> float:
        return sum((2**grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(values))

    return {
        "precision": hits / k,
        "recall": hits / relevant if relevant else 0.0,
        "mrr": next((1 / (i + 1) for i, g in enumerate(gains) if g > 0), 0.0),
        "ndcg": dcg(gains) / dcg(ideal) if relevant else 0.0,
    }


def category_diversity(rows: list[dict]) -> float | None:
    """Mean pairwise Jaccard distance over result categories."""
    pairs = []
    for i, row in enumerate(rows):
        left = set(row["categories"])
        for other in rows[i + 1 :]:
            right = set(other["categories"])
            if left or right:
                pairs.append(1 - len(left & right) / len(left | right))
    return float(np.mean(pairs)) if pairs else None


def validate_benchmark(queries: list[dict], index: Index) -> None:
    if {q["split"] for q in queries} != {"validation", "test"}:
        raise ValueError("Benchmark needs validation and test queries")
    if len({q["id"] for q in queries}) != len(queries):
        raise ValueError("Duplicate benchmark query IDs")
    if len({clean(q["query"]).casefold() for q in queries}) != len(queries):
        raise ValueError("Duplicate benchmark query text")
    if len({q["intent"] for q in queries}) != len(queries):
        raise ValueError("Duplicate benchmark intent IDs")
    documents = {row["id"]: row for row in index.rows}
    for query in queries:
        if not query["grades"] or not any(query["grades"].values()):
            raise ValueError(f"No positive judgments for {query['id']}")
        for item, grade in query["grades"].items():
            row = documents.get(item)
            if row is None or type(grade) is not int or grade not in {0, 1, 2}:
                raise ValueError(f"Invalid judgment {query['id']} → {item}")
            if query.get("state") and query["state"] != row["state"]:
                raise ValueError(f"Judgment violates geographic filter for {query['id']}")
            if query.get("category") and query["category"] not in row["categories"]:
                raise ValueError(f"Judgment violates category filter for {query['id']}")
            if query.get("locality") and query["locality"] != row["locality"]:
                raise ValueError(f"Judgment violates locality filter for {query['id']}")


def batch(index: Index, settings: Ranking, queries: list[dict], mode: str, k: int) -> list[dict]:
    results = []
    for query in queries:
        filters = {key: query[key] for key in ("state", "category", "locality") if key in query}
        start = perf_counter()
        rows = rank(index, settings, query["query"], mode=mode, limit=k, **filters)
        latency = (perf_counter() - start) * 1000
        ids = [row["id"] for row in rows]
        category = filters.get("category")
        correct = len(set(ids)) == len(ids) <= k and all(
            all(row[key] == value for key, value in filters.items() if key != "category")
            and (not category or category in row["categories"])
            for row in rows
        )
        results.append(
            {
                "id": query["id"],
                "ranked_ids": ids,
                **metrics(ids, query["grades"], k),
                "ms": latency,
                "filter_correct": correct,
                "diversity": category_diversity(rows),
                "judged_fraction": sum(item in query["grades"] for item in ids) / len(ids)
                if ids
                else None,
            }
        )
    return results


def summarize(rows: list[dict], catalogue_size: int) -> dict:
    summary = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("precision", "recall", "mrr", "ndcg", "filter_correct")
    }
    for key in ("diversity", "judged_fraction"):
        present = [row[key] for row in rows if row[key] is not None]
        summary[key] = float(np.mean(present)) if present else None
    summary["catalogue_coverage"] = (
        len({item for row in rows for item in row["ranked_ids"]}) / catalogue_size
    )
    summary["median_ms"], summary["p95_ms"] = np.percentile(
        [row["ms"] for row in rows], [50, 95]
    ).tolist()
    summary["empty_queries"] = sum(not row["ranked_ids"] for row in rows)
    return summary


def unsupported(index: Index, settings: Ranking, queries: list[str], mode: str) -> list[dict]:
    return [
        {
            "query": query,
            "returned_ids": [row["id"] for row in rank(index, settings, query, mode=mode, limit=1)],
        }
        for query in queries
    ]


def select(
    index: Index, settings: Ranking, validation: list[dict], controls: list[str], k: int
) -> tuple[dict, list[dict]]:
    results = []
    configurations = {mode: settings for mode in index.modes}

    def choose(mode: str, variants: list[Ranking], penalty: float = 0.0) -> Ranking:
        scores = []
        for setting in variants:
            validation_rows = batch(index, setting, validation, mode, k)
            ndcg = float(np.mean([row["ndcg"] for row in validation_rows]))
            checks = unsupported(index, setting, controls, mode)
            false_return = sum(bool(item["returned_ids"]) for item in checks) / len(controls)
            score = ndcg - penalty * false_return
            results.append(
                {
                    "model": mode,
                    "settings": asdict(setting),
                    "ndcg": ndcg,
                    "unsupported_return_rate": false_return,
                    "selection_score": score,
                }
            )
            scores.append(score)
        return variants[int(np.argmax(scores))]

    configurations["lexical"] = choose(
        "lexical", [replace(settings, word_weight=value) for value in (0.8, 0.5, 1.0)]
    )
    if "semantic" in index.modes:
        configurations["semantic"] = choose(
            "semantic",
            [replace(settings, semantic_min=value) for value in (0.24, 0.32, 0.36, 0.42)],
            penalty=0.25,
        )
        combined = replace(
            configurations["lexical"], semantic_min=configurations["semantic"].semantic_min
        )
        configurations["hybrid"] = choose(
            "hybrid",
            [
                replace(
                    combined, hybrid_lexical_weight=weight, rrf_k=rrf, diversity_weight=diversity
                )
                for weight, rrf, diversity in (
                    (0.5, 20, 0),
                    (0.25, 20, 0),
                    (0.75, 20, 0),
                    (0.5, 60, 0),
                    (0.5, 20, 0.05),
                )
            ],
        )
    return configurations, results


def intervals(rows: dict[str, list[dict]], seed: int) -> dict:
    query_ids = [row["id"] for row in rows["legacy"]]
    if not query_ids or any(
        [row["id"] for row in details] != query_ids for details in rows.values()
    ):
        raise ValueError("Paired bootstrap requires the same ordered queries for every model")
    generator = np.random.default_rng(seed)
    count = len(rows["legacy"])
    sample = generator.integers(0, count, size=(5000, count))
    references = {
        mode: np.array([row["ndcg"] for row in rows[mode]])
        for mode in ("legacy", "lexical", "semantic")
        if mode in rows
    }
    result = {}
    for name, details in rows.items():
        scores = np.array([row["ndcg"] for row in details])
        result[name] = {
            label: np.percentile(values[sample].mean(axis=1), [2.5, 97.5]).tolist()
            for label, values in {
                "ndcg": scores,
                **{f"delta_vs_{mode}": scores - values for mode, values in references.items()},
            }.items()
        }
    return result


def figure(path: Path, summary: dict, confidence: dict, k: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(summary)
    mean = np.asarray([summary[name]["ndcg"] for name in names])
    bounds = np.asarray([confidence[name]["ndcg"] for name in names])
    fig, axis = plt.subplots(figsize=(7.4, 3.8), layout="constrained")
    axis.bar(
        names,
        mean,
        color="#286553",
        yerr=np.maximum(0, [mean - bounds[:, 0], bounds[:, 1] - mean]),
        capsize=4,
    )
    axis.set(
        ylim=(0, 1), ylabel=f"NDCG@{k}", title="Held-out retrieval with query bootstrap intervals"
    )
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    fig.savefig(path, dpi=155, metadata={"Software": "Place Recommender"})
    plt.close(fig)


def evaluate(
    catalogue: Path,
    artifact: Path,
    benchmark: Path,
    output: Path,
    settings: Ranking,
    k: int,
    controls_file: Path,
) -> None:
    if not 1 <= k <= MAX_RESULTS:
        raise ValueError("Invalid evaluation cutoff")
    start = perf_counter()
    index = Index(catalogue, artifact, expected_seed=settings.seed)
    initialization_seconds = perf_counter() - start
    queries = read_json(benchmark)
    controls = read_json(controls_file)
    if not all(controls.get(split) for split in ("validation", "test")):
        raise ValueError("Unsupported-query checks need validation and test cases")
    texts = [clean(q["query"]).casefold() for q in queries]
    texts.extend(clean(q).casefold() for split in ("validation", "test") for q in controls[split])
    if "" in texts or len(set(texts)) != len(texts):
        raise ValueError("Benchmark and control queries must be nonempty and distinct")
    validate_benchmark(queries, index)
    phases = {
        split: [q for q in queries if q["split"] == split] for split in ("validation", "test")
    }
    for mode in index.modes:
        rank(index, settings, "walk by the sea", mode=mode, limit=k)
    configurations, tuning = select(
        index, settings, phases["validation"], controls["validation"], k
    )
    results = {
        mode: batch(index, configurations[mode], phases["test"], mode, k) for mode in index.modes
    }
    confidence = intervals(results, settings.seed)
    summary = {mode: summarize(rows, len(index.rows)) for mode, rows in results.items()}
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "results.json",
        {
            "k": k,
            "queries": dict(Counter(q["split"] for q in queries)),
            "catalogue_size": len(index.rows),
            "benchmark_sha256": sha256(benchmark),
            "unsupported_control_sha256": sha256(controls_file),
            "catalogue_sha256": index.manifest["catalogue_sha256"],
            "artifact_bytes": artifact.stat().st_size,
            "index_manifest": index.manifest,
            "python": platform.python_version(),
            "platform": platform.system() + " " + platform.machine(),
            "initialize_seconds": initialization_seconds,
            "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if platform.system() == "Darwin" else 1024),
            "selected_configurations": {mode: asdict(cfg) for mode, cfg in configurations.items()},
            "validation_sensitivity": tuning,
            "test": summary,
            "bootstrap_95": confidence,
            "unsupported_test": {
                mode: unsupported(index, configurations[mode], controls["test"], mode)
                for mode in configurations
            },
            "queries_test": results,
        },
    )
    figure(output / "ndcg.png", summary, confidence, k)
    event("evaluation_complete", report=str(output), models=list(index.modes))
