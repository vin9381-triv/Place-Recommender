# Place Recommender V2.0.0

Place Recommender V2 is a local search and recommendation demo for Indian travel destinations. It supports natural-language queries, state and union territory filters, destination types, and explanations backed by Wikidata sources.

- Collect and search Wikidata destinations. The archived evaluation catalogue included 1,609 destinations across 28 states and eight union territories.
- Compare the original TF-IDF/KMeans baseline with lexical search, MiniLM embeddings, and weighted reciprocal rank fusion.
- Run a reproducible CPU build with Python 3.12 and uv, or the lexical-only Docker image. Collect Wikidata locally before building the index.
- Inspect aggregate evaluation results and query bootstrap intervals. On the 20-query provisional public benchmark, lexical, semantic and hybrid achieved 0.300, 0.481 and 0.492 NDCG@5. The hybrid-minus-semantic interval includes zero.
- Use the optional local workbook workflow to reproduce the historical baseline if you have an authorized copy.

The upgrade was developed with AI assistance. Its existing relevance labels are partial and provisional. The [evaluation guide](evaluation.md) documents how to supply new independent judgments. Run the application with the commands in the [README](../README.md).
