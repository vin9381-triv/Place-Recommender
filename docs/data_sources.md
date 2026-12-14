# Public data and collection

Wikidata structured entity data is CC0. The collector uses Wikidata Query Service (WDQS) to discover exact instance classes or a UNESCO designation for items with India as country, then issues small WDQS entity batches for English labels, short descriptions, coordinates, heritage designations and administrative parent claims. It walks up to seven administrative levels, accepts a single recognized Indian state or territory, and keeps coordinates only when one Earth coordinate pair is available. The class mapping is explicit and gives a controllable sample of attractions and natural features. It favors sites that Wikidata editors have classified and geographically linked. [Wikidata licensing](https://www.wikidata.org/wiki/Wikidata:Licensing) · [Data access](https://www.wikidata.org/wiki/Wikidata:Data_access)

The client uses one request at a time, an identifying User-Agent, 1.25 seconds between requests, bounded retries, and `Retry-After` where provided. Responses are cached atomically by request URL. Reuse the cache directory to resume after an interruption. Use a new cache directory for a fresh collection, then compare it with the prior snapshot before replacing the demo catalogue. The snapshot records actual retrieval timestamps and source URLs. Live endpoints and offset-based discovery can change over time. This release includes the collector and summary results. Collect locally to prepare an index. A fresh collection may differ from the archived evaluation catalogue. [API etiquette](https://www.mediawiki.org/wiki/API:Etiquette) · [WDQS API](https://www.wikidata.org/wiki/Wikidata:SPARQL_query_service/API)

| Candidate | License and access | Decision |
| --- | --- | --- |
| Wikidata | CC0 structured data. Public WDQS and Action API subject to service policies. | Collect entity descriptions and claims with URLs. |
| Wikivoyage | CC BY-SA text with attribution and share-alike. Media licenses vary. Action API policies also apply. | Consider a separate, revision-attributed description layer in a later release. No text or media copied. |
| OpenStreetMap | ODbL database with attribution and share-alike. Public Nominatim discourages ongoing bulk geocoding. | Consider a separate ODbL extract if fine-grained geographic coverage is needed. No bulk geocoding or OSM import. |
| Incredible India | Terms restrict reproduction and redistribution without applicable authorization. Content Hub has its own access and use terms. | No content collected or redistributed. |

[Wikivoyage copyright](https://en.wikivoyage.org/wiki/Wikivoyage:Copyrights) · [OSM copyright](https://www.openstreetmap.org/copyright) · [Nominatim usage](https://operations.osmfoundation.org/policies/nominatim/) · [Incredible India terms](https://www.incredibleindia.gov.in/en/terms-of-use)

The historical benchmark used a workbook archived separately from this release. V2's demo and Docker image use the separate CC0 catalogue. The workbook's rating formula caches are only used for the historical baseline. Entity descriptions are short and English-only. A separate Wikidata probe for explicit sport and use claims on 100 sampled beaches, parks, mountains and lakes returned zero claims. The demo therefore exposes destination types and available source text without an activities filter. It also lacks verified reviews and real-time operating details. The processed schema supports multiple provenance URLs and conservative geographic deduplication. A cross-source merge remains untested because the production snapshot uses one licensed source.


## Collection results

The initial combined SPARQL discovery and transitive-geography query timed out. Separate discovery worked, while Action API enrichment returned sustained `maxlag` errors. The working alternative used small WDQS batches and resolved administrative parents locally. The waterfall pilot discovered 15 candidates, retained eight across seven jurisdictions, and excluded seven with missing or ambiguous geography.

The first broad sample retained 1,073 of 1,516 candidates across 35 jurisdictions. The refresh corrected class IDs for Hindu temples, gurdwaras and lighthouses, added islands and mausoleums, queried the UNESCO heritage designation and included the sourced Minicoy lighthouse as a coverage seed. It discovered 2,200 unique candidates. The geography rule excluded 512 and the English-label or mapped-category rule excluded 76. The original preparation merged one co-located Ladakh record and yielded 1,611. The release audit merged two more Bengaluru lake aliases, removed one implausible coordinate, and decoded two apostrophes in entity labels. The corrected catalogue has 1,609 destinations across all 36 jurisdictions. The coverage figures describe the archived audited collection. A fresh collection does not apply those manual alias corrections automatically. [Minicoy lighthouse entity](https://www.wikidata.org/wiki/Q22696416)

| Field or unit | Historical workbook | Wikidata snapshot after preparation |
| --- | ---: | ---: |
| Destinations | 530 | 1,609 |
| States or territories | 9 mapped trip-base states | 36 destination jurisdictions |
| Descriptions | 530, with 445 ending in an ellipsis | 1,421, mostly short English descriptions |
| Coordinate pairs | 0 | 1,321 |
| Verified review ratings | 0 | 0 |
| Synthetic historical caches | 530 | 0 |

Local preparation writes counts by class and jurisdiction to `data/processed/quality.json`. Geography is based on source claims without independent boundary validation. Coverage ranges from one entry in Dadra and Nagar Haveli and Daman and Diu to more than 150 in Kerala. The cap of 150 per class limits endpoint cost and uses Wikidata entity URI order. The sample offers no ranking by popularity or accessibility and does not estimate representativeness. No availability claims are inferred from type or coordinates. WDQS snapshots do not expose the source revision in this pipeline, so the project preserves the retrieval timestamp and entity URL.


## Redistribution

The public catalogue originates in Wikidata structured entity claims and retains entity URLs and collection timestamps. Wikidata releases that data under CC0. Project attribution remains useful for verification. The pinned MiniLM revision is distributed by its upstream publisher under Apache-2.0. The application downloads weights from upstream and distribution bundles contain no model weights. Anyone redistributing a separate weight bundle must comply with Apache-2.0 redistribution terms. [Wikidata licensing](https://www.wikidata.org/wiki/Wikidata:Licensing) · [Pinned model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf) · [Apache-2.0 terms](https://www.apache.org/licenses/LICENSE-2.0)

The historical workbook is a user-supplied local input. Its redistribution permission is unresolved. The workbook is covered by the private project backup and requires independently established permission before redistribution.
