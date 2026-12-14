import pytest
from openpyxl import Workbook

from place_recommender.collect import decode_bindings, find_states
from place_recommender.data import clean, historical, normalize, valid_rating


def test_normalization(source_rows):
    rows, quality = normalize(source_rows, {"Goa", "Kerala", "Delhi"})
    assert rows[0]["categories"] == ["beach"]
    assert quality["missing_states"] == ["Delhi"]
    assert quality["coordinates"] == 2
    assert clean("ＡＢ\n\t name") == "AB name"


@pytest.mark.parametrize("value", ["4.5", 0, 6, None, True, float("nan"), float("inf")])
def test_invalid_rating(value):
    assert valid_rating(value) is None


def test_rating_keeps_valid_fraction():
    assert valid_rating(4.25) == 4.25


def test_bad_coordinates_and_missing_values(source_rows):
    source_rows[0].update(latitude=120, description=None, rating=9)
    rows, _ = normalize(source_rows, {"Goa", "Kerala"})
    assert (rows[0]["latitude"], rows[0]["longitude"], rows[0]["rating"]) == (None, None, None)
    assert rows[0]["description"] == ""


def test_unknown_state_rejected(source_rows):
    source_rows[0]["state"] = "Kochi"
    with pytest.raises(ValueError, match="recognized state"):
        normalize(source_rows, {"Goa", "Kerala"})


def test_merge_by_id_or_name_and_distance(source_rows):
    base = source_rows[0]
    base["source_urls"] = ["https://example.org/1"]
    duplicate = {
        **base,
        "id": "Q5",
        "name": "seabreeze   beach",
        "latitude": 15.0001,
        "source_urls": ["https://example.org/2"],
    }
    distant = {**duplicate, "id": "Q6", "latitude": 15.5}
    rows, quality = normalize(source_rows + [duplicate, distant, dict(base)], {"Goa", "Kerala"})
    assert quality["duplicates_merged"] == 2
    assert rows[0]["source_urls"] == ["https://example.org/1", "https://example.org/2"]
    assert rows[-1]["id"] == "Q6"


def test_conflicting_identity_rejected(source_rows):
    with pytest.raises(ValueError, match="Conflicting identity"):
        normalize(source_rows + [{**source_rows[0], "state": "Kerala"}], {"Goa", "Kerala"})


def test_historical_ratings_separate(tmp_path):
    workbook = Workbook()
    workbook.active.append(["State", "Title", "Type", "Description", "Rating"])
    workbook.active.append(["Guwahati", "Example A", "Park", "Public garden", 4])
    workbook.active.append(["Kochi", "Example B", "Museum", "Local museum", "=RANDBETWEEN(3,5)"])
    path = tmp_path / "historical.xlsx"
    workbook.save(path)
    rows, _ = normalize(historical(path), {"Assam", "Kerala"})
    by_name = {row["name"]: row for row in rows}
    assert by_name["Example A"]["locality"] == "Guwahati"
    assert by_name["Example A"]["state"] == "Assam"
    assert by_name["Example A"]["historical_rating"] == 4
    assert by_name["Example B"]["historical_rating"] is None
    assert all(row["rating"] is None for row in rows)


def test_india_catalogue_suppresses_geographic_outlier(source_rows):
    source_rows[0].update(latitude=17.9099132, longitude=-77.5121196)
    rows, _ = normalize(source_rows, {"Goa", "Kerala"})
    assert rows[0]["latitude"] is None and rows[0]["longitude"] is None


def test_wikidata_ancestry_preserves_ambiguity():
    entity = "http://www.wikidata.org/entity/"
    bindings = [
        {"item": {"value": entity + "Q1"}, "parent": {"value": entity + "Q2"}},
        {"item": {"value": entity + "Q1"}, "parent": {"value": entity + "Q3"}},
        {"item": {"value": entity + "Q2"}, "code": {"value": "IN-GA"}},
        {"item": {"value": entity + "Q3"}, "code": {"value": "IN-KL"}},
    ]
    assert find_states("Q1", decode_bindings(bindings), {"GA": "Goa", "KL": "Kerala"}) == {
        "Goa",
        "Kerala",
    }
