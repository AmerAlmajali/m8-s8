"""
Evaluate BM25, Dense, Hybrid, and Router on the 60-query labeled set.

Usage:
    python evaluate_router.py
"""

import json

import weaviate
from sentence_transformers import SentenceTransformer

from retrieval_helpers import (
    bm25_search,
    dense_search,
    hybrid_search,
)

from router import routed_search

# ------------------------------------------------------------------
# Evaluation Function
# ------------------------------------------------------------------


def evaluate_retriever(eval_path, search_fn, k_values=(5, 10)):
    """
    Evaluate a retriever against the labeled set.

    Metrics:
        recall@5
        recall@10
        MRR

    Also reports metrics split by query type.
    """

    rows = []

    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                rows.append(json.loads(line))

    max_k = max(k_values)

    hits5 = []
    hits10 = []
    mrr_scores = []

    by_type = {}

    for row in rows:

        query = row["query"]
        gold = row["gold_doc_id"]
        qtype = row["query_type"]

        retrieved = search_fn(
            query,
            k=max_k,
        )

        hit5 = 1 if gold in retrieved[:5] else 0
        hit10 = 1 if gold in retrieved[:10] else 0

        mrr = 0.0

        if gold in retrieved:
            rank = retrieved.index(gold) + 1
            mrr = 1.0 / rank

        hits5.append(hit5)
        hits10.append(hit10)
        mrr_scores.append(mrr)

        if qtype not in by_type:
            by_type[qtype] = {
                "hits5": [],
                "hits10": [],
                "mrr": [],
            }

        by_type[qtype]["hits5"].append(hit5)
        by_type[qtype]["hits10"].append(hit10)
        by_type[qtype]["mrr"].append(mrr)

    def mean(values):
        if not values:
            return 0.0

        return round(sum(values) / len(values), 4)

    return {
        "recall@5": mean(hits5),
        "recall@10": mean(hits10),
        "mrr": mean(mrr_scores),
        "by_type": {
            qtype: {
                "recall@5": mean(stats["hits5"]),
                "recall@10": mean(stats["hits10"]),
                "mrr": mean(stats["mrr"]),
            }
            for qtype, stats in by_type.items()
        },
    }


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

EVAL_PATH = "data/retrieval_eval.jsonl"

client = weaviate.Client("http://localhost:8080")

embedder = SentenceTransformer("all-MiniLM-L6-v2")


# ------------------------------------------------------------------
# BM25
# ------------------------------------------------------------------

bm25_metrics = evaluate_retriever(
    EVAL_PATH,
    lambda q, k: bm25_search(
        client,
        q,
        k,
    ),
)


# ------------------------------------------------------------------
# Dense
# ------------------------------------------------------------------

dense_metrics = evaluate_retriever(
    EVAL_PATH,
    lambda q, k: dense_search(
        client,
        q,
        k,
        embedder,
    ),
)


# ------------------------------------------------------------------
# Hybrid
# ------------------------------------------------------------------

hybrid_metrics = evaluate_retriever(
    EVAL_PATH,
    lambda q, k: hybrid_search(
        client,
        q,
        k,
        embedder,
        alpha=0.5,
    ),
)


# ------------------------------------------------------------------
# Router
# ------------------------------------------------------------------

router_metrics = evaluate_retriever(
    EVAL_PATH,
    lambda q, k: routed_search(
        client,
        q,
        k,
        embedder,
    ),
)


# ------------------------------------------------------------------
# Results
# ------------------------------------------------------------------

print("\n" + "=" * 80)
print("BM25")
print("=" * 80)
print(json.dumps(bm25_metrics, indent=4))

print("\n" + "=" * 80)
print("DENSE")
print("=" * 80)
print(json.dumps(dense_metrics, indent=4))

print("\n" + "=" * 80)
print("HYBRID")
print("=" * 80)
print(json.dumps(hybrid_metrics, indent=4))

print("\n" + "=" * 80)
print("ROUTER")
print("=" * 80)
print(json.dumps(router_metrics, indent=4))

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

print(
    f"BM25    -> Recall@5={bm25_metrics['recall@5']:.4f} "
    f"Recall@10={bm25_metrics['recall@10']:.4f} "
    f"MRR={bm25_metrics['mrr']:.4f}"
)

print(
    f"DENSE   -> Recall@5={dense_metrics['recall@5']:.4f} "
    f"Recall@10={dense_metrics['recall@10']:.4f} "
    f"MRR={dense_metrics['mrr']:.4f}"
)

print(
    f"HYBRID  -> Recall@5={hybrid_metrics['recall@5']:.4f} "
    f"Recall@10={hybrid_metrics['recall@10']:.4f} "
    f"MRR={hybrid_metrics['mrr']:.4f}"
)

print(
    f"ROUTER  -> Recall@5={router_metrics['recall@5']:.4f} "
    f"Recall@10={router_metrics['recall@10']:.4f} "
    f"MRR={router_metrics['mrr']:.4f}"
)
