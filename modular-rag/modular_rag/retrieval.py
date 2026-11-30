from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np

from .documents import Chunk


@dataclass
class Candidate:
    index: int
    chunk: Chunk
    retrievals: list[dict] = field(default_factory=list)
    cosine: float | None = None
    # The query (whole question or a clause) that the cosine above was measured against.
    cosine_query: str | None = None
    relevance: float | None = None
    rerank_score: float | None = None

    def to_dict(self):
        return asdict(self)


class Retriever(Protocol):
    def retrieve(self, question: str, limit: int) -> list[Candidate]: ...


def unit_query(encoder, question, dimensions):
    vector = np.asarray(encoder.query(question), dtype=np.float32)
    if vector.shape != (dimensions,) or not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
        raise ValueError("Query encoder returned an invalid vector.")
    return vector / np.linalg.norm(vector)


class KeywordRetriever:
    def __init__(self, store):
        self.store = store

    def retrieve(self, question, limit):
        scores = self.store.lexical.scores(question)
        order = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], i))[:limit]
        return [Candidate(i, self.store.chunks[i], [{"retriever":"keyword", "query":question, "rank":r, "raw_score":float(scores[i])}])
                for r, i in enumerate(order, 1)]


class SemanticRetriever:
    def __init__(self, store, get_encoder):
        self.store, self.get_encoder = store, get_encoder

    def retrieve(self, question, limit):
        query = unit_query(self.get_encoder(), question, self.store.vectors.shape[1])
        scores = self.store.vectors @ query
        order = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-float(scores[i]), i))[:limit]
        return [Candidate(i, self.store.chunks[i], [{"retriever":"semantic", "query":question, "rank":r, "raw_score":float(scores[i])}])
                for r, i in enumerate(order, 1)]


def collect(plan, registry, limit):
    """Union candidates by ID. Raw scores from different retrievers are never added."""
    candidates = {}
    for step in plan.steps:
        if step.retriever not in registry:
            raise ValueError(f"Retriever not registered: {step.retriever}")
        for hit in registry[step.retriever].retrieve(step.query, limit):
            if hit.chunk.id in candidates:
                candidates[hit.chunk.id].retrievals.extend(hit.retrievals)
            else:
                candidates[hit.chunk.id] = hit
    return list(candidates.values())
