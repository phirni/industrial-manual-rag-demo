"""Run the small, labeled retrieval benchmark and save standard ranking metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Sequence

from rag_prototype import (
    BM25,
    DenseRetriever,
    HybridRetriever,
    SentenceTransformerEmbedder,
    chunk_pages,
    load_pdf_pages,
)


def ranking_metrics(retrieved: Sequence[tuple[str, int]], gold: set[tuple[str, int]], k: int) -> dict[str, float]:
    top = list(retrieved[:k])
    relevant_ranks = [rank for rank, item in enumerate(top, start=1) if item in gold]
    hits = len(relevant_ranks)
    precision = hits / k if k else 0.0
    recall = hits / len(gold) if gold else 0.0
    reciprocal_rank = 1 / relevant_ranks[0] if relevant_ranks else 0.0
    dcg = sum(1 / math.log2(rank + 1) for rank in relevant_ranks)
    ideal_count = min(len(gold), k)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return {
        f"precision@{k}": precision,
        f"recall@{k}": recall,
        f"mrr@{k}": reciprocal_rank,
        f"ndcg@{k}": dcg / idcg if idcg else 0.0,
        f"hit@{k}": float(bool(relevant_ranks)),
    }


def run_benchmark(docs_dir: Path, questions_path: Path, output_path: Path, methods: list[str], k: int) -> list[dict[str, object]]:
    pages = load_pdf_pages(docs_dir)
    chunks = chunk_pages(pages)
    benchmark = json.loads(questions_path.read_text(encoding="utf-8"))
    bm25 = BM25(chunks)
    embedder = SentenceTransformerEmbedder() if any(method in {"dense", "hybrid"} for method in methods) else None
    retrievers = {}
    for method in methods:
        if method == "bm25":
            retrievers[method] = bm25
        elif method == "dense":
            retrievers[method] = DenseRetriever(chunks, embedder)
        elif method == "hybrid":
            retrievers[method] = HybridRetriever(chunks, embedder)
        else:
            raise ValueError(f"Unknown retriever: {method}")

    rows: list[dict[str, object]] = []
    for method, retriever in retrievers.items():
        for item in benchmark:
            hits = retriever.search(item["question"], top_k=k)
            found = list(dict.fromkeys((hit.chunk.source, hit.chunk.page) for hit in hits))
            gold = {(entry["source"], int(entry["page"])) for entry in item["gold"]}
            metrics = ranking_metrics(found, gold, k)
            rows.append(
                {
                    "question_id": item["id"],
                    "method": method,
                    "question": item["question"],
                    "should_abstain": item["should_abstain"],
                    "gold_source_pages": "; ".join(f"{source}:p{page}" for source, page in sorted(gold)),
                    "retrieved_source_pages": "; ".join(f"{source}:p{page}" for source, page in found),
                    **metrics,
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    answerable = [row for row in rows if row["gold_source_pages"]]
    print(f"Saved {len(rows)} question-method results to {output_path}")
    for method in methods:
        subset = [row for row in answerable if row["method"] == method]
        if subset:
            mean_hit = sum(float(row[f"hit@{k}"]) for row in subset) / len(subset)
            mean_mrr = sum(float(row[f"mrr@{k}"]) for row in subset) / len(subset)
            print(f"{method}: answerable hit@{k}={mean_hit:.3f}, mrr@{k}={mean_mrr:.3f} ({len(subset)} questions)")
    print("The two unanswerable questions are included for review; retrieval ranking alone does not score LLM abstention.")
    return rows


def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", type=Path, default=base.parent / "docs")
    parser.add_argument("--questions", type=Path, default=base / "benchmark_questions.json")
    parser.add_argument("--output", type=Path, default=base / "evaluation" / "retrieval_benchmark.csv")
    parser.add_argument("--methods", default="bm25", help="Comma-separated list: bm25,dense,hybrid")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    run_benchmark(args.docs_dir, args.questions, args.output, [part.strip() for part in args.methods.split(",")], args.k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

