"""Rerank a candidate pool independently of how it was retrieved."""

from typing import Protocol
import numpy as np

from .lexical import query_codes, tokenize


class Reranker(Protocol):
    def rank(self, question, candidates, store, query_vector): ...


def annotate(question, candidates, store, query_vector, step_vectors=None):
    """Score each candidate against the whole question and the queries that retrieved it.

    A clause query in a multi-query plan fetches evidence for one part of the
    question; that excerpt is judged by its best match (whole question or the clause
    that found it), so evidence for the second part is not marked down.
    """
    codes = query_codes(question, store.lexical.postings)
    step_vectors = step_vectors or {}
    for hit in candidates:
        options = [(question, query_vector)] + [
            (r["query"], step_vectors[r["query"]]) for r in hit.retrievals if r["query"] in step_vectors]
        query, best = max(((q, float(store.vectors[hit.index] @ v)) for q, v in options), key=lambda pair: pair[1])
        hit.cosine, hit.cosine_query = float(np.clip(best, -1, 1)), query
        # A deterministic identifier bonus, not an LLM or cross-encoder score.
        exact = bool(codes & set(tokenize(hit.chunk.search_text)))
        hit.relevance = min(1.0, max(0.0, hit.cosine) + (0.25 if exact else 0))


class IdentityReranker:
    def rank(self, question, candidates, store, query_vector):
        return list(candidates)


class MMRReranker:
    def __init__(self, weight=0.8):
        self.weight = weight

    def rank(self, question, candidates, store, query_vector):
        remaining, selected = list(candidates), []
        while remaining:
            def score(hit):
                redundancy = max((float(store.vectors[hit.index] @ store.vectors[s.index]) for s in selected), default=0)
                return self.weight * hit.relevance - (1 - self.weight) * max(0, redundancy)
            best = max(remaining, key=lambda h: (score(h), -h.index))
            best.rerank_score = float(score(best))
            selected.append(best)
            remaining.remove(best)
        return selected
