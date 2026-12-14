"""Validate and prepare public and historical destination catalogues."""

import hashlib
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .io import atomic_path, read_json

SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("name", pa.string()),
        ("state", pa.string()),
        ("locality", pa.string()),
        ("categories", pa.list_(pa.string())),
        ("description", pa.string()),
        ("latitude", pa.float64()),
        ("longitude", pa.float64()),
        ("rating", pa.float64()),
        ("historical_rating", pa.float64()),
        ("source_urls", pa.list_(pa.string())),
        ("source_revision", pa.int64()),
        ("collected_at", pa.string()),
        ("license", pa.string()),
    ]
)
BASES = {
    "Guwahati": "Assam",
    "Ahmedabad": "Gujarat",
    "Vadodara": "Gujarat",
    "Rajkot": "Gujarat",
    "Bhavnagar": "Gujarat",
    "Gurgaon": "Haryana",
    "Kochi": "Kerala",
    "Kozhikode": "Kerala",
    "Thrissur": "Kerala",
    "Kannur": "Kerala",
    "Pune": "Maharashtra",
    "Mumbai": "Maharashtra",
    "Nashik": "Maharashtra",
    "Aurangabad": "Maharashtra",
    "Shillong": "Meghalaya",
    "Jowai": "Meghalaya",
    "Amritsar": "Punjab",
    "Jaipur": "Rajasthan",
    "Udaipur": "Rajasthan",
    "Jodhpur": "Rajasthan",
    "Bikaner": "Rajasthan",
    "Gangtok": "Sikkim",
    "Namchi": "Sikkim",
}


def clean(value: str | None) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Expected a text field")
    return " ".join(unicodedata.normalize("NFKC", value).split())


def name_key(value: str) -> str:
    return " ".join(re.findall(r"\w+", clean(value).casefold()))


def valid_rating(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 1 <= value <= 5:
        return float(value)
    return None


def valid_coordinates(lat: object, lon: object) -> bool:
    # Broad sanity bounds for the Indian catalogue, including the islands.
    # A point within this envelope still needs separate jurisdiction validation.
    return (
        type(lat) in {float, int}
        and type(lon) in {float, int}
        and 6 <= lat <= 38
        and 66 <= lon <= 99
    )


def distance_km(a: dict, b: dict) -> float:
    lat1, lon1, lat2, lon2 = map(
        math.radians, (a["latitude"], a["longitude"], b["latitude"], b["longitude"])
    )
    h = math.sin((lat2 - lat1) / 2) ** 2
    h += math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 12742 * math.asin(min(1.0, math.sqrt(h)))


def normalize(rows: list[dict], states: set[str]) -> tuple[list[dict], dict]:
    normalized = []
    by_id: dict[str, dict] = {}
    by_name: dict[tuple, list] = defaultdict(list)
    counts: Counter = Counter(input_rows=len(rows))
    for source in rows:
        row = {column: source.get(column) for column in SCHEMA.names}
        for key in ("id", "name", "state", "locality", "description", "license"):
            row[key] = clean(row[key])
        if not row["id"] or not name_key(row["name"]) or row["state"] not in states:
            raise ValueError(f"Missing identifier, title or recognized state: {row['id']!r}")
        if not isinstance(row["categories"], list):
            raise ValueError("Categories must be a list")
        row["categories"] = sorted(
            {clean(category).casefold() for category in row["categories"]} - {""}
        )
        row["source_urls"] = sorted(set(source.get("source_urls", [])))
        row["rating"] = valid_rating(row["rating"])
        row["historical_rating"] = valid_rating(row["historical_rating"])
        if not valid_coordinates(row["latitude"], row["longitude"]):
            row["latitude"], row["longitude"] = None, None
        key = (row["state"], name_key(row["name"]))
        duplicate = by_id.get(row["id"])
        if duplicate and (duplicate["state"], name_key(duplicate["name"])) != key:
            raise ValueError(f"Conflicting identity for {row['id']}")
        if duplicate is None and row["latitude"] is not None:
            duplicate = next(
                (
                    other
                    for other in by_name[key]
                    if other["latitude"] is not None and distance_km(row, other) <= 0.25
                ),
                None,
            )
        if duplicate is not None:
            counts["duplicates"] += 1
            duplicate["source_urls"] = sorted(set(duplicate["source_urls"] + row["source_urls"]))
            duplicate["categories"] = sorted(set(duplicate["categories"] + row["categories"]))
            by_id[row["id"]] = duplicate
        else:
            normalized.append(row)
            by_id[row["id"]] = row
            by_name[key].append(row)
    normalized.sort(key=lambda row: row["id"])
    coverage = Counter(row["state"] for row in normalized)
    quality = {
        "input_rows": counts["input_rows"],
        "rows": len(normalized),
        "duplicates_merged": counts["duplicates"],
        "descriptions": sum(bool(row["description"]) for row in normalized),
        "coordinates": sum(row["latitude"] is not None for row in normalized),
        "ratings": sum(row["rating"] is not None for row in normalized),
        "historical_ratings": sum(row["historical_rating"] is not None for row in normalized),
        "categories": dict(
            sorted(Counter(c for row in normalized for c in row["categories"]).items())
        ),
        "states": dict(sorted(coverage.items())),
        "missing_states": sorted(states - coverage.keys()),
    }
    if not normalized:
        raise ValueError("The catalogue contains no destination records")
    return normalized, quality


def historical(path: Path) -> list[dict]:
    try:
        from openpyxl import load_workbook
    except ModuleNotFoundError as exc:
        raise ValueError("Workbook import requires the historical extra") from exc

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        iterator = workbook.active.values
        expected = ("State", "Title", "Type", "Description", "Rating")
        if next(iterator, None) != expected:
            raise ValueError(f"Unexpected workbook header, expected {expected}")
        result = []
        for locality, name, category, description, rating in iterator:
            key = f"{name_key(locality)}|{name_key(name)}"
            result.append(
                {
                    "id": "legacy-" + hashlib.sha256(key.encode()).hexdigest()[:20],
                    "name": name,
                    "state": BASES.get(clean(locality)),
                    "locality": locality,
                    "description": description,
                    "categories": [category],
                    "historical_rating": rating,
                    "license": "unverified",
                }
            )
        return result
    finally:
        workbook.close()


def prepare(source: Path, output: Path, states: set[str]) -> dict:
    if source.suffix.lower() == ".xlsx":
        rows = historical(source)
    else:
        snapshot = read_json(source)
        if snapshot.get("schema_version") != 1 or not isinstance(
            snapshot.get("destinations"), list
        ):
            raise ValueError("Expected a version 1 destination snapshot")
        rows = snapshot["destinations"]
    rows, quality = normalize(rows, states)
    with atomic_path(output) as temporary:
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), temporary)
    return quality
