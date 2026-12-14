# Offline evaluation

## Benchmark and protocol

The public benchmark has 10 validation and 20 held-out travel queries. It covers coastal, heritage, religious, arts, wildlife, mountain, cave and wetland intents across many jurisdictions. The historical benchmark uses 5 validation and 12 held-out queries, with the workbook's exact trip-base filter available to every model. Each intent is distinct within its benchmark. The queries were written as travel scenarios without copying whole description passages. The evaluator checks IDs, grades and filters against the prepared catalogue before ranking.

The V2 coding agent authored the judgments with AI assistance, based on known landmark facts and catalogue records before viewing model-ranked benchmark results. The public judgments include short rationales and can be checked using each item's Wikidata source URL. There is no independent human annotation round or estimate of inter-annotator agreement. Grades are 2 for a direct match, 1 for a partial match and 0 for a reviewed mismatch. Judgment coverage is incomplete. The public semantic and hybrid runs judged about 27% and 22% of returned results respectively on average across nonempty queries. When an item has no judgment it receives zero gain. Recall is relative to known positives. Small geographic candidate sets can make the K-slot denominator conservative.

The unsupported-query controls use four validation prompts and six disjoint test prompts. They include opaque tokens, punctuation and unrelated tasks. The validation set reflects failure modes observed during exploratory development. The controls offer simple abstention checks and do not cover difficult travel-domain negatives. A model counts as returning on a control when it supplies at least one result.

Every model uses the same catalogue, query split, filters and cutoff in each experiment. The public legacy variant has no usable ratings and sorts eligible cluster members by ID. The historical variant uses cached random ratings solely to reproduce the original ordering behavior. Lexical tuning selects the word/character mix by validation NDCG. Semantic tuning maximizes validation NDCG minus one quarter of the validation unsupported return rate. Hybrid reuses the selected lexical mix and semantic minimum. It selects the fusion settings by validation NDCG. The final configurations use only validation data for selection. An earlier exploratory pass over the positive test sets preceded the unsupported-query experiment, so the final scores should not be presented as a preregistered untouched test. The two benchmarks are separate experiments with different intents and catalogue content, so their scores should be interpreted separately.

## Metrics

- Precision@5 divides the number of positive judgments retrieved by five. Recall@5 divides that count by the number of known positives.
- MRR@5 is reciprocal rank of the first positive, or zero when absent within five. NDCG@5 uses gain `2^grade − 1` and logarithmic rank discount relative to the ideal judged order.
- Catalogue coverage divides distinct returned IDs across test queries by catalogue size. Diversity averages within-query pairwise Jaccard distances between category sets where there is a valid pair.
- Filter correctness requires every result to respect the filter, be unique and remain within the result limit. An empty result respects the filter.
- Query latency is warmed CPU ranking time in one process. It includes vectorization or encoding, prefiltering, ranking and explanation construction. It excludes HTTP and plotting. Combined index initialization and process peak RSS include shared libraries and the model.

## Results

### Public catalogue

| Model | Precision | Recall | MRR | NDCG | Catalogue coverage | Diversity | Median / p95 ms | Unsupported returns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy | 0.070 | 0.325 | 0.203 | 0.221 | 4.7% | 0.653 | 0.59 / 0.74 | 5/6 |
| word | 0.070 | 0.300 | 0.233 | 0.250 | 2.6% | 0.423 | 0.84 / 0.93 | 0/6 |
| char | 0.080 | 0.350 | 0.317 | 0.325 | 3.4% | 0.619 | 0.93 / 1.04 | 4/6 |
| lexical | 0.080 | 0.350 | 0.283 | 0.300 | 3.2% | 0.549 | 1.51 / 1.76 | 1/6 |
| semantic | 0.160 | 0.625 | 0.446 | 0.481 | 4.5% | 0.560 | 12.63 / 14.29 | 0/6 |
| hybrid | 0.160 | 0.650 | 0.447 | 0.492 | 4.9% | 0.628 | 14.31 / 15.41 | 1/6 |

Returned items met their declared catalogue filters. Combined initialization took 3.50 s, peak RSS was 573 MiB and the numeric artifact was 3.07 MiB. RSS covers the combined evaluation process.


### Historical catalogue

| Model | Precision | Recall | MRR | NDCG | Catalogue coverage | Diversity | Median / p95 ms | Unsupported returns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy | 0.117 | 0.333 | 0.294 | 0.267 | 10.4% | 0.758 | 0.45 / 0.58 | 5/6 |
| word | 0.150 | 0.500 | 0.486 | 0.437 | 5.1% | 0.611 | 0.79 / 0.97 | 1/6 |
| char | 0.217 | 0.708 | 0.667 | 0.608 | 7.9% | 0.578 | 1.07 / 1.16 | 2/6 |
| lexical | 0.217 | 0.750 | 0.729 | 0.655 | 7.2% | 0.622 | 1.62 / 1.76 | 1/6 |
| semantic | 0.250 | 0.833 | 0.819 | 0.719 | 10.2% | 0.675 | 11.26 / 12.75 | 0/6 |
| hybrid | 0.233 | 0.792 | 0.819 | 0.714 | 10.2% | 0.675 | 13.37 / 14.33 | 1/6 |

Returned items met their declared catalogue filters. Combined initialization took 3.57 s, peak RSS was 581 MiB and the numeric artifact was 4.09 MiB. RSS covers the combined evaluation process.


## Sensitivity and uncertainty

Public validation NDCG was 0.402, 0.413 and 0.400 for word shares 0.80, 0.50 and 1.00. The historic split also selected a 0.50 share. On the public semantic split, cosine floors 0.24, 0.32 and 0.36 each scored 0.752 validation NDCG. Their unsupported return rates were 75%, 25% and 0%. The 0.42 floor reduced validation NDCG to 0.552. This selected 0.36 for public runtime. The historical split chose 0.24 because all validation controls already abstained at that floor.

Public hybrid validation NDCG was 0.739 for the chosen lexical fusion share 0.25, compared with 0.726 at 0.50 and 0.654 at 0.75. With share 0.50, increasing the RRF constant from 20 to 60 or adding a 0.05 repeated-category penalty kept validation NDCG at 0.726. Neither additional choice earned a place in the default. The standalone word and character rows are modality ablations. The historical split chose equal fusion weights. Ratings were disabled for V2 rankers.

The paired query bootstrap resamples ordered model-query pairs 5,000 times. On the public split, the semantic-minus-legacy NDCG interval was [0.051, 0.452], the hybrid-minus-legacy interval was [0.071, 0.460], and hybrid-minus-semantic was [−0.059, 0.096]. On the historical split, hybrid-minus-semantic was [−0.106, 0.100]. These unadjusted descriptive intervals reflect a small constructed query sample. The experiment offers no independently validated estimate of user satisfaction or proof that the leading method generalizes.

The release audit independently reproduced the original outputs, then reran both benchmarks after the catalogue corrections and a documented historical grade correction. The earlier public legacy NDCG was 0.239. It is now 0.221 on the corrected catalogue. Semantic and hybrid stayed at 0.481 and 0.492 at three decimals. Correcting the historical Umananda judgment changed the historical semantic score from 0.704 to 0.719 without changing ranked destination IDs. The original benchmark inputs and per-query outputs are archived separately. This release includes the aggregate results above. For the grade correction, the query specifically required Nilachal Hill, while the source places Umananda on Peacock Island. [Assam district authority](https://kamrupmetro.assam.gov.in/tourist-place-detail/271)

## Evaluate a local collection

Save your own query judgments in `data/evaluation/queries.json`. Use a JSON array of records with a unique string `id`, a unique `intent`, a `split` of `validation` or `test`, a `query`, and `grades` mapping candidate IDs to integer grades 0, 1 or 2. Each query needs at least one positive grade. Optional `state`, `category` and `locality` fields restrict eligible candidates. Candidate IDs must exist in the Parquet catalogue and satisfy the query filters. Put distinct unsupported-query prompts in `data/evaluation/unsupported_queries.json` as an object with nonempty `validation` and `test` arrays of strings.

Collect and prepare the dataset using the README. For all retrieval modes, build the semantic index with the experiment config before running the evaluator.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked --extra semantic place --config configs/experiment.toml train --semantic --download
uv run --locked --extra semantic place --config configs/experiment.toml evaluate \
  --benchmark data/evaluation/queries.json \
  --controls data/evaluation/unsupported_queries.json \
  --output data/evaluation/reports
```

Omit the semantic extra and training flags to evaluate only the lexical and legacy modes. The evaluator writes a local report with ranked IDs, metrics and input hashes. Use fresh human judgments for stronger evaluation. The recorded benchmarks used earlier catalogues and judgment files, so a new collection or new judgments will produce different results.

The historical workflow accepts an authorized workbook with the original column layout. Supply the matching judgments if you choose to evaluate it. The public demo requires neither input.

```bash
uv run --locked --extra historical place prepare --source "$HISTORICAL_XLSX" \
  --catalogue data/processed/historical.parquet --quality data/processed/historical_quality.json
```
