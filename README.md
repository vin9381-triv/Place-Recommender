# Place Recommender V2

Place Recommender ranks Indian destinations from a natural-language query and optional state, union territory and destination-type filters. The Flask demo explains each result and links back to Wikidata. Search runs locally after collection and index preparation.

The undergraduate project used TF-IDF, two KMeans clusters and a rating sort. The AI-assisted V2 work adds a data collector, typed preprocessing, lexical and MiniLM retrieval, weighted rank fusion, and an offline evaluation pipeline.

## Collect data and run the app

Install Python 3.12 and [uv](https://docs.astral.sh/uv/), then run these commands from the repository root.

```bash
uv sync --locked --python 3.12
uv run --locked place collect --seed-id Q22696416
uv run --locked place prepare
uv run --locked place train
uv run --locked place serve
```

Open [the local demo](http://127.0.0.1:8000). The app defaults to lexical search. Collection needs internet access to the public Wikidata Query Service and may take several minutes. Requests are cached under `data/raw/wikidata/`, so you can rerun the same command after an interruption. The collector writes `data/raw/wikidata_india.json`. Preparation creates `data/processed/places.parquet` and a quality report. Training builds `artifacts/places.npz`. All generated files stay local and are ignored by Git. Collection results can change as Wikidata changes. [Data sources and coverage](docs/data_sources.md)

To refresh the catalogue from the live service, run `uv run --locked place collect --seed-id Q22696416 --cache data/raw/wikidata-refresh` with a new cache directory, then rerun preparation and training.

### Optional semantic and hybrid search

After preparation, build the index with the pinned MiniLM weights. The first download needs internet access. Later builds can omit `--download` when the model is cached.

```bash
uv run --locked --extra semantic place train --semantic --download
```

Start one of the following modes. Stop any running server on port 8000 before switching.

```bash
uv run --locked --extra semantic place serve --model semantic
# Or start hybrid retrieval using the same index:
uv run --locked --extra semantic place serve --model hybrid
```

### API and local verification

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/api/recommendations \
  -H 'Content-Type: application/json' \
  -d '{"query":"beach with views of the sea","state":"Goa","limit":3}'

uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv lock --check
```

The tests and CI can run without network access after dependencies are installed. To try the pipeline before collecting live data, run preparation with `--source tests/fixtures/catalogue.json`, followed by training and serving. The four records in that fixture are synthetic and for testing only.

For a local Docker build, run the collection step first to create `data/raw/wikidata_india.json`. The image prepares and trains the lexical index from that local input during the build.

```bash
docker build -t place-recommender:v2 .
docker run --rm -p 127.0.0.1:8000:8000 place-recommender:v2
```

## Retrieval models

| Model | Ranking |
| --- | --- |
| Legacy | TF-IDF on descriptions, nearest of two KMeans clusters, then historical rating or stable ID |
| Lexical | Weighted word and character TF-IDF cosine over title, category and description |
| Semantic | Cosine of normalized 384-dimensional MiniLM embeddings |
| Hybrid | Weighted reciprocal rank fusion of eligible lexical and semantic ranks |

The collector, preparation and training commands run separately from the API. The API checks that the catalogue and index match before serving results. The optional historical workflow requires an authorized workbook supplied by the user. [Architecture and API](docs/architecture.md) · [Retrieval methodology](docs/methodology.md)

## Documented benchmark results

The audited public benchmark used a 1,609-destination catalogue across 28 states and eight union territories. That count describes the prior collection. New collections can differ.

| Model | Public NDCG@5, 20 queries | Historical NDCG@5, 12 queries |
| --- | ---: | ---: |
| Legacy | 0.221 | 0.267 |
| Word TF-IDF | 0.250 | 0.437 |
| Character TF-IDF | 0.325 | 0.608 |
| Lexical | 0.300 | 0.655 |
| Semantic | 0.481 | 0.719 |
| Hybrid | 0.492 | 0.714 |

The experiments used small, partial, AI-assisted relevance judgments. The paired hybrid-minus-semantic interval includes zero on both benchmarks. The release includes aggregate results and evaluation code. To evaluate a fresh collection, supply your own query judgments and control prompts using the [evaluation guide](docs/evaluation.md).

## Project documentation

[Data sources](docs/data_sources.md) · [Technical learning guide](docs/technical_learning_guide.md) · [Interview preparation](docs/interview_preparation.md) · [Development summary](docs/development_summary.md) · [Release notes](docs/release_notes.md)

Wikidata structured data is available under CC0. MiniLM is fetched from its upstream publisher under Apache-2.0. The public application and tests require no historical workbook. [Wikidata licensing](https://www.wikidata.org/wiki/Wikidata:Licensing) · [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
