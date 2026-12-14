# Interview preparation

Use the answers as reasoning prompts. Redraw the pipeline and explain an actual scored query from the experiment output. Describe your contribution transparently. The original undergraduate implementation introduced the workbook, Flask form, description TF-IDF, state-field filtering, two KMeans clusters and rating-based ordering. V2 collection, modularization, retrieval comparisons, tests and documentation were developed with AI assistance. In an interview, state which V2 implementation choices you have personally reviewed, reproduced or modified.

## Foundations

1. **What problem does the project solve?** It ranks a fixed catalogue of Indian destinations for a current natural-language preference and respects explicit geographic and type filters. It demonstrates content retrieval for a visitor with no interaction history.
2. **Why is this a recommender if there are no user accounts?** The system recommends items using explicit current preferences rather than learned user-item affinity. It is appropriately described as a content-based search and recommendation demo.
3. **What was wrong with the original state selector?** The workbook called its locality field `State`. Its values included Guwahati and Kochi. The original filter needed an exact trip-base name. The public index uses administrative claims for a state or territory.
4. **Why preserve the original workbook?** It provides an auditable record and lets us measure a historically plausible baseline. Its description rights are unverified, and the generated rating caches have no validity as reviews.
5. **How did you determine the ratings were synthetic?** The Excel rating cells were formula cells. The shared formulas contain `RANDBETWEEN(3,5)`. After an Excel recalculation the cached values can change.
6. **How do term frequency and IDF differ?** TF is the count within a document. IDF uses the number of catalogue documents containing the term. Term counts express within-document emphasis and IDF gives comparatively rare terms more weight.
7. **Why smooth IDF?** Adding one to document counts avoids a zero denominator and reduces instability with rare terms. The trailing one keeps corpus-wide terms at IDF 1 in this formulation.
8. **Why normalize vectors?** Once both vectors have unit L2 norm, their dot product is cosine. This makes lexical comparisons depend on term proportions and weights, with reduced influence from overall magnitude.
9. **What happens to an unseen query token?** Word TF-IDF ignores it because the query uses the training vocabulary. Character n-grams may still find useful overlaps. MiniLM can encode subword pieces, with no guarantee they carry useful meaning.
10. **What does a CSR matrix store?** It stores nonzero values, column indices and an offset array identifying where each row begins. For short documents with a large vocabulary this avoids representing large numbers of zeros.
11. **Why use word and character n-grams?** Word n-grams capture phrases and familiar names. Character n-grams can recover spelling variants and approximate transliterations. Character overlap can also reward unrelated partial strings.

## Modeling and data

12. **What objective does KMeans optimize?** It minimizes the sum of squared Euclidean distances from documents to their assigned centroid. Cluster membership is a coarse proxy for similarity and can exclude good near-boundary candidates.
13. **Is KMeans on normalized TF-IDF equivalent to cosine clustering?** No. Ordinary KMeans computes Euclidean centroids, whose norms generally differ. Spherical KMeans renormalizes centroid directions.
14. **Why two clusters?** Two clusters reproduce the original design. No independent evidence establishes the choice as optimal. Validation compares direct retrieval with this historical baseline.
15. **How did you handle randomness?** KMeans uses an explicit seed and ten initializations. The bootstrap seed is fixed. A deterministic destination ID breaks score ties.
16. **How does MiniLM turn text into a vector?** A tokenizer emits subword pieces, a transformer produces contextual token vectors, masked mean pooling averages the valid token representations, and L2 normalization makes scoring a dot product.
17. **Did you fine-tune MiniLM?** The V2 experiment uses the published, revision-pinned weights. Index training precomputes embeddings without updating model parameters.
18. **Why use a bi-encoder?** It lets us compute document vectors offline and encode only the query online. A cross-encoder could rerank candidates with joint attention and would cost an inference pass per pair.
19. **What does the semantic score tell a user?** It is vector alignment on the encoder’s representation. It is useful evidence of relatedness and lacks probability calibration or causal explanation.
20. **How does reciprocal rank fusion work?** It sums weighted reciprocal functions of one-based rank. Missing or ineligible modalities contribute zero. It lets either retriever bring a destination into the final list.
21. **Why use RRF instead of adding raw cosines?** Lexical and semantic cosines can have different distributions even with the same numeric range. RRF avoids direct score calibration. It discards confidence gaps between consecutive ranks.
22. **How is dataset identity maintained?** The public ID is a Wikidata QID. Dedup also merges a matching normalized name and state within 250 m. The release audit reviewed two additional lake aliases and retained both source IDs in each merge. This heuristic can miss same-place aliases and potentially merge nearby same-name features.
23. **What does 36-jurisdiction coverage mean?** At least one catalogue record was retained in each state and union territory. It does not establish equal representation, coverage of every district or independent verification of source claims.
24. **Why use Wikidata and defer other sources?** Wikidata has CC0 structured claims and supports reproducible provenance. Wikivoyage text and OpenStreetMap data have separate attribution and share-alike requirements. Official portal terms restrict reuse.

## Experiments and engineering

25. **What is a relevance judgment?** A grade records whether an item satisfies an intent. In this benchmark, 2 means a direct match, 1 a defensible partial match and 0 an explicitly checked mismatch. Rarely judged items and unclear cases limit conclusions.
26. **Explain NDCG@5.** Compute discounted graded gain over the top five and divide by the gain of the ideal order from the available judgments. Early highly relevant items matter most.
27. **How can MRR improve while recall stays flat?** The first relevant result can move from rank four to rank one while the number of judged positives in the top five remains the same.
28. **What does partially judged precision mean?** It counts only judged positives in a requested prefix. An unjudged destination receives zero. A plausible new recommendation can therefore score as a miss.
29. **How did you avoid circular evaluation?** Candidate judgments were hand-authored with AI assistance from source facts and identities before reading model rankings. The rankers never produce the labels. Hyperparameters use the validation split.
30. **Does fitting TF-IDF on the full catalogue leak test data?** It is appropriate for fixed-catalogue retrieval because all indexed documents are available at inference and test query judgments are absent. A future-destination experiment would require a different temporal split.
31. **Why compute paired intervals?** Models run on the same queries. Resampling query-level score differences preserves that pairing and tracks how much differences vary across the small query set.
32. **What can you say about generalization?** Semantic retrieval performed well on this provisional sample. More representative queries, independent annotators, richer judgments and a pre-registered final test are needed to generalize.
33. **How did you test filters and missing artifacts?** The evaluation validates every returned item against the filter. Unit and Flask integration tests exercise geography, invalid requests, duplicates, empty results and HTTP 503 when an artifact is missing.
34. **How does V2 avoid unsafe model loading?** Runtime uses numeric NPZ data with pickle disabled, validates matrix shape and values, and checks catalogue and runtime metadata. The pretrained transformer weights are revision-pinned safetensors with remote code disabled.
35. **Why keep lexical search as the default?** It requires the core dependency set, loads quickly and is fast. A user can build the optional MiniLM index and compare models. The quality and latency measurements come from the same machine with separate limitations.
36. **What would you improve first?** Commission two independent sets of judgments, adjudicate disagreements and add harder travel-domain no-match queries. Then test threshold calibration and catalogue enrichment on validation data before reopening the final benchmark.
