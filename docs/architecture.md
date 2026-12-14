# Architecture and JSON API

## Entry points and data flow

| Stage | Command and output |
| --- | --- |
| Collect | `place collect` discovers Wikidata candidate IDs, caches each response under `data/raw/`, and writes `data/raw/wikidata_india.json` with provenance. |
| Prepare | `place prepare` normalizes text and categories, validates fields, merges conservative duplicates and reads the local JSON snapshot and writes Parquet plus JSON quality counts. |
| Train | `place train` builds sparse TF-IDF and a historical cluster baseline. `--semantic` adds pinned MiniLM vectors to the numeric artifact. |
| Evaluate | `place --config configs/experiment.toml evaluate` takes locally supplied validation, test and control queries. |
| Serve | `place serve` loads the prepared index through a Flask app factory. Waitress serves HTML and JSON on loopback by default. |

Collection and training happen before serving. A catalogue SHA-256, artifact schema number, scikit-learn version, semantic model ID, revision, and training seed bind the index to its inputs. Catalogue data and its digest are read from the same open file even if preparation replaces the underlying path. Numeric arrays are loaded with pickle disabled. TF-IDF vocabulary and IDF arrays are validated and reconstructed, CSR structure is checked, and semantic embeddings must have the correct shape, finite values and near-unit norms. Build outputs are written to temporary files in the destination directory and replaced atomically. A catalogue, seed or artifact mismatch returns an unavailable status until rebuilt. State and type input use the same Unicode and whitespace normalization as search.

The catalogue is small enough for exact scoring after prefiltering. Parquet provides a typed portable schema and compact interchange. An additional query engine or ANN index adds operational work for little benefit at this size. Query logs include model, result count and whether filters were applied. They exclude free-text queries. No cookies, API credentials or external frontend assets are needed.

## Routes

| Method and path | Behavior |
| --- | --- |
| `GET /` | Render the form. |
| `POST /` | Render the search results and explanation evidence with Jinja autoescaping. |
| `GET /health` | Return ready status, catalogue size and available models. HTTP 503 when loading fails. |
| `POST /api/recommendations` | Receive a JSON object and return ordered results. |

All recommendation fields are optional. `query` is text up to 300 characters. `state` and `category` match catalogue values case-insensitively. `limit` is an integer from 1 to 30, with a default of five. `model` can be `legacy`, `word`, `char`, `lexical`, `semantic` or `hybrid`. The last two require the semantic artifact and a locally cached model. Unknown models or filters and invalid JSON return HTTP 400. Bodies above 16 KiB return HTTP 413. A successful query with no eligible candidates returns `{"results":[]}`. Blank input browses eligible destinations alphabetically.

Results contain a stable ID, name, jurisdiction, category list, description, nullable coordinates and rating, provenance fields, score and evidence. The public build contains no ratings. Scores are meaningful within each model. Legacy and browse results use a null score because the sort does not expose cosine. For semantic explanations the displayed cosine is a model signal, and for lexical explanations the matched terms are literal matches in indexed fields. Source links distinguish catalogue evidence from inferred relevance.

## Configuration and delivery

`configs/recommender.toml` holds public runtime defaults. `configs/experiment.toml` records pre-selection experiment settings. Supply `--config` before the command for another TOML file. The CLI accepts explicit data and artifact paths and `PLACE_HOST`, `PLACE_PORT` and `PLACE_MODEL` for serving. The container builds the lexical index from the locally collected snapshot and runs as UID 65532. Bind its port to loopback for local use. The CI workflow checks Python source, tests and a local HTTP health and search run using a synthetic catalogue.
