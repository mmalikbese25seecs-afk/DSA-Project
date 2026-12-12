# Combines keyword search and semantic search using Reciprocal Rank Fusion (RRF)
import json
import time

import numpy as np

import semantic_search as semantic
from search import SearchEngine   # change "search" if your keyword file has another name

CANDIDATES = 50   # results taken from each method
RRF_K = 60        # standard RRF constant
TOP_K = 10        # final results shown


class HybridSearch:

    def __init__(self):
        self.keyword = SearchEngine()

        # semantic search returns this many results
        semantic.TOP_K = CANDIDATES

        self.words, self.matrix = semantic.load_glove(semantic.GLOVE)
        self.vectors = np.load(semantic.VECTORS_FILE)
        self.ids = np.load(semantic.IDS_FILE)
        self.idf = semantic.load_json(semantic.IDF_FILE)

    def search(self, query):
        keyword_results = self.keyword.search(query, page_size=CANDIDATES)["results"]
        rankings = {"keyword": [r["doc_id"] for r in keyword_results]}

        # author: searches are for names, so meaning-based search is skipped
        if not query.lower().startswith("author:"):
            ids, _ = semantic.search(query, self.words, self.matrix, self.idf,
                                     self.vectors, self.ids)
            rankings["semantic"] = [int(i) for i in ids]

        # RRF: a paper gets 1 / (K + rank) from each list it appears in
        scores = {}
        found_by = {}

        for method, doc_ids in rankings.items():
            for rank, doc_id in enumerate(doc_ids, start=1):
                scores[doc_id] = scores.get(doc_id, 0) + 1 / (RRF_K + rank)
                found_by.setdefault(doc_id, []).append(f"{method} #{rank}")

        best = sorted(scores, key=lambda d: (-scores[d], d))[:TOP_K]

        return [(doc_id, found_by[doc_id]) for doc_id in best]


def main():
    engine = HybridSearch()
    results = []

    print("Type a query, a result number to open it, or 'quit' to exit.")

    while True:
        query = input("\nSearch: ").strip()

        if query.lower() in ("quit", "exit", "q"):
            break

        if not query:
            continue

        if query.isdecimal() and 1 <= int(query) <= len(results):
            doc = engine.keyword.get_document(results[int(query) - 1][0])
            print(json.dumps(doc, indent=2, ensure_ascii=False))
            continue

        start = time.perf_counter()
        results = engine.search(query)
        elapsed = (time.perf_counter() - start) * 1000

        print(f"\n{len(results)} results in {elapsed:.2f} ms")

        for rank, (doc_id, sources) in enumerate(results, start=1):
            paper = engine.keyword.metadata[doc_id]
            print("-" * 60)
            print(f"#{rank}  {paper['title']} ({paper['year']})")
            print(f"Found by: {', '.join(sources)}")
            print(paper["snippet"])


if __name__ == "__main__":
    main()