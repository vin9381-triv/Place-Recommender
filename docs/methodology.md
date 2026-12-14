# Retrieval methodology

## Data contract

A destination is an identified catalogue item. The pipeline keeps a coordinate pair when the source resolves to one unambiguous Earth location. Names and categories are normalized with Unicode NFKC, whitespace compression and case folding where appropriate. Public IDs use Wikidata QIDs. Workbook IDs derive from normalized title and trip base. Exact identity duplicates merge first. Rows with a matching normalized name and jurisdiction also merge if both coordinates are within 250 m by Haversine distance. The first deterministic source row supplies display fields. The merged row retains both source URLs and type evidence. Same-name destinations with missing or distant coordinates remain distinct by default. The release snapshot records reviewed alias merges with both source IDs. A broad coordinate envelope detects gross coordinate errors and does not establish state boundaries. Entity complexes and their named components can both appear.

Trip-base mapping is used for data comparison. Historical benchmark filters use the original locality field. For public search, the provider’s administrative claims define the exact state or union-territory filter.

## Models

**Legacy.** An L2-normalized unigram TF-IDF vector $x_i$ represents each description. KMeans minimizes $\sum_i \lVert x_i-\mu_{c_i}\rVert_2^2$ with two clusters, seed 0 and ten initializations. Squared Euclidean assignment can be calculated by minimizing $\lVert\mu_c\rVert_2^2-2x_q^\top\mu_c$ because the query norm is common to every cluster. The historical benchmark restricts candidates to the original trip base, keeps the assigned cluster and sorts by the cached workbook rating with a deterministic ID tie-break. On the public catalogue, ratings are absent and ID breaks ties. Both settings preserve the coarse cluster restriction.

**Lexical.** For term $t$, smooth IDF is $1+\log((1+N)/(1+df_t))$. Raw term counts are multiplied by IDF and each row is L2-normalized. Word unigrams and bigrams use scikit-learn’s English stop words. The character-within-word index spans lengths 3–5 and uses at most 30,000 features. Documents join name, type labels and source description. A query is transformed with the saved vocabulary and IDF. Word and character scores are combined as $\alpha s_w+(1-\alpha)s_c$. The experiments compare $\alpha$ of 0.8, 0.5 and 1.0. Scores under 0.10 do not enter the lexical list.

**Semantic.** all-MiniLM-L6-v2 maps English inputs to 384-dimensional vectors. Its pretrained transformer contextualizes tokens. Attention-mask-aware mean pooling averages real token representations, and normalization makes dot products equal cosine similarity. The pinned model truncates inputs beyond 256 word pieces. Offline training precomputes catalogue rows. Query embedding is the main online cost. Validation checks a small grid of cosine floors and penalizes nonempty results on unsupported control queries. The selected threshold remains an uncalibrated heuristic.

**Hybrid.** Within filtered candidates, each modality contributes $w_m/(k+r_m)$ when the destination meets its score threshold. Ranks are one-based. The implementation scales the sum by $k+1$ for presentation. Weighted RRF avoids summing scores whose distributions differ. A single eligible modality can still nominate a result. Optional rating adds at most the configured bound and only uses a validated public rating. Optional diversity subtracts a small penalty when a type has already appeared. Neither is enabled in the selected public configuration. Displayed scores precede diversity reranking.

**Edge cases.** State and category eligibility precede scoring and fusion. Blank text browses alphabetically. Punctuation-only text returns an empty result. Lexical candidates need a positive score above the gate. A nonblank semantic query can still resemble an unrelated catalogue entry. Cosine and RRF scores are ranking evidence with limited calibration. Results are sorted deterministically by ID when scores tie.

## Alternatives

BM25 would account for document length more explicitly and is a useful extension for longer source text. An exhaustive sparse and dense scan suits this catalogue. At a larger scale, a filtered inverted index and approximate nearest neighbors could improve throughput after measuring recall loss and filter behavior. Collaborative or personalized models need genuine interactions. The workbook rating caches supply no such signal.
