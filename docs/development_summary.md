# Development summary

The undergraduate project introduced the workbook-driven Flask form, TF-IDF, two KMeans clusters, locality filtering and rating-based ordering. The AI-assisted V2 modernization added a Wikidata catalogue, explicit preparation and build steps, sparse retrieval, MiniLM, weighted reciprocal rank fusion, a JSON API and offline benchmarks. The project owner can use the learning guide and run the pipeline to review those additions before discussing them in interviews.

The final release audit independently rebuilt and evaluated the project. It removed the historical workbook from the release tree, introduced an authorized user-supplied workbook workflow, reviewed aliases and coordinates, corrected one historical relevance grade, and hardened artifact and evaluation validation. The original workbook remains locally available for authorized historical reproduction. The older commits and workbook are part of the private backup.

The archived public benchmark catalogue contained 1,609 destinations in 28 states and eight union territories. Public NDCG@5 is 0.221 for the legacy baseline, 0.300 for lexical, 0.481 for semantic and 0.492 for hybrid on 20 test queries. The paired hybrid-minus-semantic interval spans zero. The demo defaults to lexical retrieval for faster initialization and a smaller dependency set. [Evaluation](evaluation.md)

The release package contains source code, locked dependencies, synthetic fixtures and aggregate results. Collect Wikidata locally to build an index. Historical material and experiment inputs are archived separately.
