import io

import pytest

from place_recommender.api import create_app
from place_recommender.models import Ranking


@pytest.fixture
def client(paths):
    return create_app(*paths, Ranking()).test_client()


def test_home_and_health(client):
    page = client.get("/")
    assert page.status_code == 200
    assert b"What would you like to see?" in page.data
    assert "frame-ancestors 'none'" in page.headers["Content-Security-Policy"]
    assert client.get("/static/site.css").status_code == 200
    assert client.get("/health").json["catalogue_size"] == 4


def test_html_escapes_untrusted_catalogue_text(client):
    response = client.post("/", data={"query": "maritime", "state": "Goa", "limit": "3"})
    assert response.status_code == 200
    assert b"Coastal Gallery" in response.data
    assert b"<script>alert(1)</script>" not in response.data
    assert b"&lt;script&gt;alert(1)&lt;/script&gt;" in response.data


def test_json_api_filters_quietly(client):
    response = client.post(
        "/api/recommendations", json={"query": "mountain", "state": "Kerala", "limit": 1}
    )
    assert response.status_code == 200
    assert [row["id"] for row in response.json["results"]] == ["Q2"]
    assert "historical_rating" not in response.json["results"][0]


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"query": 4},
        {"limit": "4"},
        {"limit": False},
        {"state": "Mumbai"},
        {"query": "x" * 301},
        {"model": "semantic"},
        {"unknown": True},
    ],
)
def test_invalid_api_json(client, payload):
    assert client.post("/api/recommendations", json=payload).status_code == 400


def test_oversized_body(client):
    response = client.post(
        "/api/recommendations",
        input_stream=io.BytesIO(b"x" * 20_000),
        content_length=20_000,
        content_type="application/json",
    )
    assert response.status_code == 413


def test_missing_artifact_is_unavailable(paths):
    catalogue, artifact = paths
    client = create_app(catalogue, artifact.with_name("missing.npz"), Ranking()).test_client()
    assert client.get("/health").status_code == 503
    assert client.get("/").status_code == 503
    assert client.post("/api/recommendations", json={}).status_code == 503


def test_normalized_filter_preserves_geography(client):
    response = client.post(
        "/api/recommendations", json={"state": "Ｇｏａ", "category": "  BEACH  "}
    )
    assert response.status_code == 200
    assert [row["id"] for row in response.json["results"]] == ["Q1"]
