# Technical learning guide

Work through the mathematics using three toy descriptions before reading the implementation. Then try the synthetic catalogue, trace one retrieval query, and use the interview guide to explain both a success and a failure.

## 1. Retrieval and the problem definition

**What and why.** Content-based retrieval finds catalogue items that match a current preference. A fixed catalogue supplies cold-start coverage for destinations and users. No account history is needed. Destination filtering and relevance are separate operations. A result can score well and still be ineligible for a requested state.

**Mathematics and code.** Define $C_f=\{d\in C : f(d)=1\}$ and rank only $C_f$ by the model score $s(q,d)$. The rank function in `ranking.py` builds this subset, computes scores and returns an ordered prefix. Try a query with a regional filter and inspect the explanation evidence in the API.

**Trade-off and interview prompt.** A collaborative model could learn user tastes or popular combinations with behavior logs. With only descriptions and categories, a content model can struggle with subjective preferences. Explain what interaction data would make an implicit-feedback model defensible.

## 2. TF-IDF from term counts

**What and why.** Term frequency measures presence inside one document. Inverse document frequency reduces the effect of terms found throughout the catalogue. Word bigrams distinguish phrases such as “national park” from independent words.

**Mathematics and code.** For vocabulary term $t$, let $c(t,d)$ be its raw count and let $df_t$ count catalogue documents containing it. The index uses $idf_t=1+\ln((N+1)/(df_t+1))$, $u_t=c(t,d)\cdot idf_t$ and $x=u/\lVert u\rVert_2$ when the norm is positive. With three documents, a term occurring once across the collection has IDF $1+\ln(4/2)\approx1.693$. A term in all three has IDF 1. For raw coordinates $u=(2,1)$ the normalized vector is $(2/\sqrt{5},1/\sqrt{5})$. In `models.py`, training fits separate word and character vocabularies. Queries reuse the same IDF and indices. A term that only appears at query time has no stored coordinate.

**Trade-off and interview prompt.** Unigrams are robust for tiny corpora. Bigrams add phrases and sparsity. Character n-grams accommodate spelling variations and transliterations, with a risk of incidental substrings. Stop-word lists can remove useful terms. BM25 uses saturating tf and document length normalization. Explain why a train-time vocabulary must be reused at inference.

## 3. Cosine similarity and memory

**What and why.** Cosine measures directional alignment. Two descriptions with identical term proportions have cosine 1 even when a document repeats every term. Models can use exact matrix-vector products at this scale.

**Mathematics and code.** $\cos(x,q)=x^\top q/(\lVert x\rVert_2\lVert q\rVert_2)$. For $x=(1,0)$ and $q=(0.6,0.8)$, cosine is 0.6. L2 normalization makes scoring a dot product for nonzero rows. Zero lexical vectors generate zero evidence and never enter lexical ranking. Dense vectors occupy $O(ND)$ values. CSR stores nonzero values, column indices and row offsets with $O(\operatorname{nnz}+N)$ entries. `row_cosine` multiplies a filtered CSR matrix by one sparse query and materializes only a vector of scores. MiniLM stores 384 float32 values, or roughly 1.5 KiB of raw embedding data per row before compression.

**Trade-off and interview prompt.** Sparse features have interpretable coordinates. Semantic vectors have no term-index mapping but capture contextual similarity. A word vocabulary of 30,000 features can be mostly zeros per destination. Explain why a dense matrix wastes memory here while a dense 384-dimensional embedding is reasonable.

## 4. KMeans and the legacy baseline

**What and why.** KMeans partitions feature vectors into $K$ Euclidean clusters. The original workflow used two clusters as a coarse relevance filter, followed by rating order.

**Mathematics and code.** Minimize $J=\sum_i \lVert x_i-\mu_{c_i}\rVert_2^2$. Lloyd’s algorithm alternates assigning each $x_i$ to a nearest centroid and updating that centroid to its assigned mean. Each exact step does not increase the objective. Initialization can change the local optimum. Query cluster assignment in `Index.cluster` uses the expansion $\lVert q-\mu\rVert^2=\lVert q\rVert^2-2q^\top\mu+\lVert\mu\rVert^2$. KMeans uses seed 0 and ten restarts for the historical comparison.

**Trade-off and interview prompt.** A cluster discards potentially relevant documents near its boundary, and a cluster mean is generally not unit norm. Spherical KMeans normalizes centroids for a different objective. Silhouette or inertia could assess cluster geometry. Ranking metrics still decide whether using clusters helps search. Explain why changing the legacy model's random rating ordering to cosine would change what the experiment measures.

## 5. Sentence embeddings and semantic retrieval

**What and why.** A sentence encoder learns a fixed-length representation in which semantically related inputs are often close. It can retrieve “wildlife sanctuary” for a query about seeing animals even when there is little exact overlap.

**Mathematics and code.** Tokenization splits text into subwords, a transformer computes contextual token vectors, and mask-aware mean pooling computes $v=\sum_j m_j h_j/\sum_j m_j$ for attention mask $m$. We store $v/\lVert v\rVert_2$. The published MiniLM model learned with a contrastive objective on pairs. A typical contrastive objective maximizes similarity of matched items relative to negatives via a softmax over candidates. This project loads the released weights, pins their revision and performs no gradient updates. `encode` creates the catalogue matrix and later embeds each query on CPU. [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

**Trade-off and interview prompt.** A bi-encoder supports precomputed document vectors. A cross-encoder jointly reads query and document, often with better precision at higher per-candidate cost. A two-stage retriever can use both. MiniLM can have weak geography, rare place names, multilingual or negation behavior. Explain why semantic cosine is not the probability that someone will enjoy a trip.

## 6. Hybrid search and reranking

**What and why.** Combining lexical and semantic rankings can recover items that one model misses. Scores from the two models have different distributions.

**Mathematics and code.** Weighted RRF computes $\sum_{m\in M(d)} w_m/(k+r_m(d))$, where $M(d)$ contains modalities for which $d$ meets that modality's gate. With $k=20$, weights 0.25 and 0.75, and ranks 2 and 1, the contribution is $0.25/22+0.75/21\approx0.0471$. A modality with no eligible rank contributes zero. The code scales the sum by 21 for display with the default $k$. Diversity optionally penalizes repeated categories. The optional rating term uses $(r-1)/4$ for valid $r\in[1,5]$ and its configured small weight.

**Trade-off and interview prompt.** Weighted score fusion can preserve absolute confidence gaps after calibration. Rank fusion normalizes away most score-scale differences and loses the difference between barely and strongly eligible. MMR can balance relevance and pairwise candidate similarity instead of using a coarse category penalty. Explain why a rating-based bonus is disabled for this catalogue.

## 7. Ranking evaluation and uncertainty

**What and why.** Offline relevance measures show which systems retrieve and rank known relevant items higher. Unjudged candidates make these estimates provisional.

**Mathematics and code.** Precision@K is judged positive returns divided by requested K. Recall@K divides the same hit count by the number of judged positives. MRR@K averages the inverse rank of the first positive, assigning zero when there is none. DCG uses graded gain $(2^g-1)/\log_2(r+1)$. NDCG divides by the best possible DCG using available judgments. For grades $[2,0,1]$, DCG@3 is $3+0.5=3.5$. With ideal grades $[2,1,0]$ the denominator is $3+1/\log_2(3)$, so NDCG is about 0.964. `evaluation.py` also measures unique catalogue coverage, category Jaccard distance, strict filter correctness, latency and peak process RSS. Identical query IDs are used when bootstrapping a difference between models.

**Trade-off and interview prompt.** For each bootstrap draw, resample test queries with replacement, calculate the mean and take percentile endpoints across 5,000 draws. With paired differences, resample a query's two scores together. These intervals describe variability across this sample. They do not account for label error and sample bias. Explain why a comparison from 20 hand-authored queries does not establish population-level performance.

## 8. Experimental design and leakage

**What and why.** Validation selects a fixed configuration. A held-out set estimates how the chosen configuration handles new intents. The query set is the evaluation unit because all candidates for each query share the same intent.

**Mathematics and code.** Select $\hat\theta=\arg\max_{\theta\in\Theta} M_{\mathrm{validation}}(\theta)$, then evaluate $M_{\mathrm{test}}(\hat\theta)$ once. For semantic threshold selection, subtract $0.25$ times the unsupported-control return rate from validation NDCG. Query judgments were written from known destination facts and catalogue records rather than from evaluated model outputs. TF-IDF statistics fit the fixed searchable catalogue without seeing relevance labels. To simulate catalogue growth, use a chronological destination ingestion experiment with a frozen vocabulary and explicit refresh rules.

**Trade-off and interview prompt.** Copying query words from documents, using tested rankers to generate gold labels, tuning on the test set, and duplicate intent paraphrases across splits can all inflate measured quality. Human double-annotation and adjudication would reduce label bias. Explain how you would construct a generalization test for a multilingual launch.

## 9. API, deployment and operating limits

**What and why.** The Flask app factory creates a small local UI and JSON interface. Waitress runs the HTTP service. Offline preparation removes training from startup and prevents app imports from triggering data downloads.

**Implementation.** Reproduce the dependency set with uv and the model with its exact revision. Parquet separates the catalogue from an NPZ that holds numeric arrays and explicit metadata. The SHA-256 rejects catalogue-index mismatches. The service returns 503 for missing artifacts and 400 for invalid fields. Jinja escapes source text and the HTTP layer limits body size. CI runs a clean lexical smoke test. Docker prepares a catalogue from a locally collected Wikidata snapshot and runs with an unprivileged UID.

**Trade-off and interview prompt.** Separate process workers can improve throughput and may duplicate model memory. At scale, benchmark concurrency, cache query embeddings where appropriate, and choose filter-aware retrieval. Explain how to roll out a new snapshot without serving an old index against new row IDs.

## 10. Study sequence

1. Recreate TF-IDF and cosine scores by hand using three small descriptions.
2. Run a filtered lexical query and inspect the same result in the API.
3. Compare public and historical NDCG values and explain the difference in labels, text and candidate sets.
4. Review an unjudged result and an unsupported control. Use the evaluation guide to prepare new judgments before inspecting model rankings.
5. Discuss what you wrote in the original project and which V2 milestones were AI-assisted. Use the [interview questions](interview_preparation.md) for rehearsal.
