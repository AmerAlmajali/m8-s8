"""Module 8 — Tuesday Stretch (Honors Track): Query Router.

Build a routing layer that classifies an incoming query into one of three
types and dispatches it to a different retrieval pipeline:
    factoid (rare entity, date, figure) -> BM25
    semantic (paraphrastic, descriptive) -> dense
    mixed / unknown -> hybrid (alpha=0.5)
"""

from __future__ import annotations

import weaviate
import numpy as np
from retrieval_helpers import bm25_search, dense_search, hybrid_search
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from retrieval_helpers import bm25_search, dense_search, hybrid_search

# ------------------------------------------------------------------
# Embedder
# ------------------------------------------------------------------

embedder = SentenceTransformer("all-MiniLM-L6-v2")


# ------------------------------------------------------------------
# Exemplar query sets
# ------------------------------------------------------------------

FACTOID_EXAMPLES = [
    "How does the 0x55555555 mask work in the OpenJDK Integer.bitCount popcount implementation?",
    "What is the AskDeveloperIfThereIsDocumentationLyingSomewhereAround pseudocode about?",
    "What is the Chromium 21.0.1180.81 SSL warnings issue when downloading APKs on Linux?",
    "Did early digital computers like ENIAC use decimal rather than binary encoding?",
    "What is the MyOtherMethod overload pattern with DefaultOtherValue parameter default?",
    "What is the EmissionFactorIndirectBackgroundVolatisation enum value in this nitrogen-loss code?",
    "How do I set up ad-blocking with the 127.0.0.1 hosts-file localhost technique on Android?",
    "What is the Composite Specification IsSatisfiedBy method that returns a boolean?",
    "What causes an EXC_BAD_ACCESS error on iOS during app testing with PhoneGap?",
    "What is the InvalidEnumArgumentException used for in this chess-piece direction-selection switch?",
]

SEMANTIC_EXAMPLES = [
    "What kind of programming languages have the highest pedagogical value?",
    "Should organizations penalize developers for the amount of defect reports filed against code they worked on?",
    "How can I sell a legacy program rewrite to the business?",
    "How can I improve my website loading speed?",
    "Does changing URL structure affect SEO rankings?",
    "What is the best internal linking strategy for a website?",
    "Will duplicate content hurt search engine rankings?",
    "Why are Android ROMs device specific?",
    "Can I install additional languages on Android?",
    "How can I troubleshoot an Android device problem?",
]

# Queries that are somewhere between lexical and semantic
MIXED_EXAMPLES = [
    "Compare two Android ROM versions",
    "Compare different SEO URL structures",
    "Which Android bootloader unlocking method is better",
    "Compare different web hosting configurations",
    "Advantages and disadvantages of custom ROMs",
    "Compare two programming frameworks",
    "Which search strategy should I choose",
    "Compare multiple software architectures",
    "Differences between two deployment approaches",
    "Tradeoffs between different database designs",
]


# ------------------------------------------------------------------
# Centroid Construction
# ------------------------------------------------------------------


def _build_centroid(texts: list[str]) -> np.ndarray:
    vectors = embedder.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.mean(vectors, axis=0)


FACTOID_CENTROID = _build_centroid(FACTOID_EXAMPLES)
SEMANTIC_CENTROID = _build_centroid(SEMANTIC_EXAMPLES)
MIXED_CENTROID = _build_centroid(MIXED_EXAMPLES)


# If top two classes are very close, classify as mixed
THRESHOLD = 0.005


def classify_query(query: str) -> str:
    """Return one of "factoid", "semantic", "mixed".

    Two valid implementations are accepted (pick one and explain in
    routing_report.md):

      Rule-based: heuristics over query length, presence of named entities
      (regex for capitalized multi-word phrases), presence of digits,
      exact-phrase quotes.

      Embedding-similarity-based: maintain three labeled exemplar query sets
      (10 each); embed the incoming query; classify to the nearest exemplar
      centroid in embedding space.
    """

    # TODO: implement either rule-based or embedding-based classifier
    q_vec = embedder.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).reshape(1, -1)

    scores = {
        "factoid": cosine_similarity(q_vec, FACTOID_CENTROID.reshape(1, -1))[0][0],
        "semantic": cosine_similarity(q_vec, SEMANTIC_CENTROID.reshape(1, -1))[0][0],
        "mixed": cosine_similarity(q_vec, MIXED_CENTROID.reshape(1, -1))[0][0],
    }

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    best_label, best_score = ranked[0]
    second_score = ranked[1][1]

    if best_score - second_score < THRESHOLD:
        return "mixed"

    return best_label


def routed_search(client: weaviate.Client, query: str, k: int, embedder) -> list[str]:
    """Dispatch to BM25 / dense / hybrid based on classify_query(query).

    Return the ordered list of doc_id strings, length <= k.
    """
    # TODO: kind = classify_query(query)
    # TODO: dispatch:
    #         "factoid"  -> bm25_search(client, query, k)
    #         "semantic" -> dense_search(client, query, k, embedder)
    #         else       -> hybrid_search(client, query, k, embedder, alpha=0.5)
    kind = classify_query(query)

    if kind == "factoid":
        return bm25_search(client, query, k)

    if kind == "semantic":
        return dense_search(client, query, k, embedder)

    return hybrid_search(client, query, k, embedder, alpha=0.5)
