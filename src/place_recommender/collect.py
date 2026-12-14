"""Collect CC0 entities sequentially with atomic per-request checkpoints."""

import hashlib
import re
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .io import event, read_json, write_json

WDQS = "https://query.wikidata.org/sparql"
AGENT = "PlaceRecommender/2.0 (https://github.com/vin9381-triv/Place-Recommender)"
ID = re.compile(r"Q[1-9]\d*\Z")
ISO_ALIASES = {"CT": "CG", "TG": "TS", "OR": "OD", "UT": "UK"}


class Client:
    """One Wikimedia request at a time with resumable response caching."""

    def __init__(self, cache: Path, delay: float = 1.25):
        self.cache = cache
        self.delay = delay
        self.next_request = 0.0

    def get(self, endpoint: str, params: dict) -> dict:
        url = f"{endpoint}?{urlencode(params)}"
        path = self.cache / (hashlib.sha256(url.encode()).hexdigest() + ".json")
        if path.exists():
            return read_json(path)
        error = None
        for attempt in range(4):
            time.sleep(max(0.0, self.next_request - time.monotonic()))
            retry_after = 0.0
            try:
                request = Request(url, headers={"User-Agent": AGENT, "Accept": "application/json"})
                with urlopen(request, timeout=30) as response:
                    import json

                    payload = json.load(response)
                if "error" not in payload:
                    envelope = {
                        "url": url,
                        "collected_at": datetime.now(UTC).isoformat(),
                        "response": payload,
                    }
                    write_json(path, envelope)
                    return envelope
                error = payload["error"]
                if error.get("code") not in {"maxlag", "ratelimited"}:
                    raise ValueError(f"Wikimedia API error: {error}")
            except HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504}:
                    raise
                error = exc
                retry = exc.headers.get("Retry-After")
                if retry:
                    try:
                        retry_after = float(retry)
                    except ValueError:
                        retry_after = (
                            parsedate_to_datetime(retry) - datetime.now(UTC)
                        ).total_seconds()
            except (URLError, TimeoutError) as exc:
                error = exc
            finally:
                self.next_request = time.monotonic() + self.delay
            if attempt < 3:
                self.next_request += max(2 ** (attempt + 1), retry_after)
        raise RuntimeError(f"Wikimedia request failed after retries: {error}")


def values(entity: dict, prop: str) -> list:
    claims = entity.get("claims", {}).get(prop, [])
    preferred = [claim for claim in claims if claim["rank"] == "preferred"]
    selected = preferred or [claim for claim in claims if claim["rank"] == "normal"]
    return [
        claim["mainsnak"]["datavalue"]["value"]
        for claim in selected
        if "datavalue" in claim["mainsnak"]
    ]


def links(entity: dict, prop: str) -> list[str]:
    return [value["id"] for value in values(entity, prop)]


def discover(client: Client, category: str, count: int, page_size: int) -> list[str]:
    if not ID.fullmatch(category):
        raise ValueError(f"Invalid category QID: {category}")
    property_id = "P1435" if category == "Q9259" else "P31"
    found = []
    for offset in range(0, count, page_size):
        size = min(page_size, count - offset)
        query = (
            f"SELECT DISTINCT ?item WHERE {{ ?item wdt:{property_id} wd:{category}; wdt:P17 wd:Q668. "
            f"}} ORDER BY ?item LIMIT {size} OFFSET {offset}"
        )
        raw = client.get(WDQS, {"query": query, "format": "json"})
        items = [
            row["item"]["value"].rsplit("/", 1)[-1]
            for row in raw["response"]["results"]["bindings"]
        ]
        found.extend(items)
        if len(items) < size:
            break
    return found


def fetch_entities(client: Client, ids: set[str], entities: dict, timestamps: dict) -> None:
    missing = sorted(ids - entities.keys())
    for start in range(0, len(missing), 50):
        batch = missing[start : start + 50]
        query = (
            "SELECT ?item ?name ?description ?parent ?code ?kind ?country ?coordinate ?heritage WHERE { VALUES ?item { "
            + " ".join(f"wd:{item}" for item in batch)
            + " } "
            + """
OPTIONAL { ?item rdfs:label ?name. FILTER(LANG(?name)="en") }
OPTIONAL { ?item schema:description ?description. FILTER(LANG(?description)="en") }
OPTIONAL { ?item wdt:P131 ?parent. }
OPTIONAL { ?item wdt:P300 ?code. }
OPTIONAL { ?item wdt:P31 ?kind. }
OPTIONAL { ?item wdt:P17 ?country. }
OPTIONAL { ?item wdt:P625 ?coordinate. }
OPTIONAL { ?item wdt:P1435 ?heritage. FILTER(?heritage = wd:Q9259) } }
"""
        )
        raw = client.get(WDQS, {"query": query, "format": "json"})
        decoded = decode_bindings(raw["response"]["results"]["bindings"])
        for item in batch:
            entities[item] = decoded.get(item, {})
            timestamps[item] = raw["collected_at"]


def decode_bindings(rows: list[dict]) -> dict:
    entities: dict = {}
    for binding in rows:
        fields = {key: field["value"] for key, field in binding.items()}
        item = fields["item"].rsplit("/", 1)[-1]
        entity = entities.setdefault(item, {"claims": {}})
        if "name" in fields:
            entity["labels"] = {"en": {"value": fields["name"]}}
        if "description" in fields:
            entity["descriptions"] = {"en": {"value": fields["description"]}}
        for key, prop in {
            "parent": "P131",
            "code": "P300",
            "kind": "P31",
            "country": "P17",
            "coordinate": "P625",
            "heritage": "P1435",
        }.items():
            if key not in fields:
                continue
            value = fields[key]
            if key == "coordinate":
                point = re.fullmatch(r"Point\(([-\d.]+) ([-\d.]+)\)", value)
                if not point:
                    continue
                value = {"longitude": float(point[1]), "latitude": float(point[2]), "globe": "/Q2"}
            elif key != "code":
                value = {"id": value.rsplit("/", 1)[-1]}
            claims = entity["claims"].setdefault(prop, [])
            claim = {"rank": "normal", "mainsnak": {"datavalue": {"value": value}}}
            if claim not in claims:
                claims.append(claim)
    return entities


def find_states(item: str, entities: dict, states: dict[str, str]) -> set[str]:
    visited = {item}
    frontier = set(links(entities[item], "P131"))
    matches = set()
    for _ in range(7):
        next_frontier = set()
        for parent in frontier - visited:
            entity = entities.get(parent, {})
            codes = [
                ISO_ALIASES.get(code[3:], code[3:])
                for code in values(entity, "P300")
                if code.startswith("IN-")
            ]
            matches.update(states[code] for code in codes if code in states)
            next_frontier.update(links(entity, "P131"))
        visited.update(frontier)
        frontier = next_frontier - visited
        if not frontier:
            break
    return matches


def collect(
    client: Client,
    categories: dict[str, str],
    states: dict[str, str],
    count: int,
    page_size: int,
    seed_ids: list[str],
) -> dict:
    if count < 1 or not 1 <= page_size <= 250 or any(not ID.fullmatch(item) for item in seed_ids):
        raise ValueError("Collection needs a positive limit, page size 1–250, and valid QIDs")
    candidates = set(seed_ids)
    discovery = {}
    for category, name in categories.items():
        items = discover(client, category, count, page_size)
        discovery[name] = len(set(items))
        event("category_discovered", category=name, count=discovery[name])
        candidates.update(items)
    entities: dict = {}
    timestamps: dict = {}
    frontier = candidates
    for _ in range(8):
        if not frontier:
            break
        fetch_entities(client, frontier, entities, timestamps)
        frontier = {
            parent for item in frontier for parent in links(entities[item], "P131")
        } - entities.keys()

    destinations = []
    rejected = {"unknown_or_ambiguous_state": 0, "missing_english_label_or_category": 0}
    for item in sorted(candidates):
        entity = entities[item]
        names = find_states(item, entities, states)
        title = entity.get("labels", {}).get("en", {}).get("value")
        categories_found = sorted(
            {
                categories[i]
                for i in (links(entity, "P31") + links(entity, "P1435"))
                if i in categories
            }
        )
        if not title or not categories_found:
            rejected["missing_english_label_or_category"] += 1
            continue
        if len(names) != 1 or set(links(entity, "P17")) - {"Q668"}:
            rejected["unknown_or_ambiguous_state"] += 1
            continue
        coordinates = {
            (coord["latitude"], coord["longitude"])
            for coord in values(entity, "P625")
            if coord.get("globe", "").endswith("/Q2")
        }
        lat, lon = next(iter(coordinates)) if len(coordinates) == 1 else (None, None)
        destinations.append(
            {
                "id": item,
                "name": title,
                "state": names.pop(),
                "categories": categories_found,
                "description": entity.get("descriptions", {}).get("en", {}).get("value", ""),
                "latitude": lat,
                "longitude": lon,
                "source_urls": [f"https://www.wikidata.org/wiki/{item}"],
                "source_revision": entity.get("lastrevid"),
                "collected_at": timestamps[item],
                "license": "CC0-1.0",
            }
        )
    return {
        "schema_version": 1,
        "source": "Wikidata",
        "settings": {
            "limit_per_class": count,
            "page_size": page_size,
            "classes": categories,
            "seed_ids": seed_ids,
        },
        "discovered_per_class": discovery,
        "unique_candidates": len(candidates),
        "rejected": rejected,
        "destinations": destinations,
    }
