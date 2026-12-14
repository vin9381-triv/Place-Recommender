from pathlib import Path

import pytest

from place_recommender.data import prepare
from place_recommender.io import read_json, write_json
from place_recommender.models import Index, Ranking, train


@pytest.fixture
def source_rows():
    return read_json(Path(__file__).parent / "fixtures" / "catalogue.json")["destinations"]


@pytest.fixture
def paths(tmp_path: Path, source_rows):
    snapshot, catalogue, artifact = [
        tmp_path / value for value in ("raw.json", "data.parquet", "index.npz")
    ]
    write_json(snapshot, {"schema_version": 1, "destinations": source_rows})
    prepare(snapshot, catalogue, {"Goa", "Kerala"})
    train(catalogue, artifact, Ranking())
    return catalogue, artifact


@pytest.fixture
def index(paths):
    return Index(*paths)
