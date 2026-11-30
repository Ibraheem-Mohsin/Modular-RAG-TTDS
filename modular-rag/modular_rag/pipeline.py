"""The composition root: stages depend on contracts and explicit registries."""

from time import perf_counter
import unicodedata

from .config import Config
from .context import ABSTENTION, BudgetContextBuilder, relevance_gate
from .embeddings import SentenceEncoder
from .generation import Answer, ExtractiveGenerator, OpenAIGenerator, citation_labels, validate_answer
from .reranking import IdentityReranker, MMRReranker, annotate
from .retrieval import KeywordRetriever, SemanticRetriever, collect, unit_query
from .routing import AdaptiveRouter, FixedRouter


class Pipeline:
    def __init__(self, store, config=None, *, encoder=None, router=None, retrievers=None,
                 reranker=None, context_builder=None, generator=None, api_key=None):
        self.store, self.config, self._encoder = store, config or Config(), encoder
        cfg = self.config
        self.router = router or (AdaptiveRouter() if cfg.router == "adaptive" else FixedRouter(cfg.router))
        self.retrievers = retrievers if retrievers is not None else {
            "keyword":KeywordRetriever(store), "semantic":SemanticRetriever(store, self.encoder)}
        self.reranker = reranker or (MMRReranker(cfg.mmr_lambda) if cfg.reranker == "mmr" else IdentityReranker())
        self.context_builder = context_builder or BudgetContextBuilder(cfg.top_k, cfg.max_per_document, cfg.context_chars)
        self.generator = generator or (OpenAIGenerator(cfg, api_key) if cfg.generator == "openai" else ExtractiveGenerator())

    def encoder(self):
        manifest = self.store.manifest
        if self._encoder is None:
            self._encoder = SentenceEncoder(manifest["model_id"], manifest["model_revision"])
        if (self._encoder.model_id, self._encoder.revision) != (manifest["model_id"], manifest["model_revision"]):
            raise ValueError("Encoder does not match this index.")
        return self._encoder

    def retrieve(self, question):
        started = perf_counter()
        question = " ".join(unicodedata.normalize("NFKC", question).split())
        if not question:
            raise ValueError("Enter a nonempty question.")
        if len(question) > 4000:
            raise ValueError("Question is too long. Use at most 4000 characters.")
        plan = self.router.plan(question, set(self.store.lexical.postings))
        candidates = collect(plan, self.retrievers, self.config.candidate_k)
        raw = [c.to_dict() for c in candidates]
        retrieved_at = perf_counter()
        if candidates:
            dimensions = self.store.vectors.shape[1]
            vector = unit_query(self.encoder(), question, dimensions)
            clauses = {step.query for step in plan.steps if step.query != question}
            step_vectors = {q: unit_query(self.encoder(), q, dimensions) for q in clauses}
            annotate(question, candidates, self.store, vector, step_vectors)
            ordered = self.reranker.rank(question, candidates, self.store, vector)
        else:
            ordered = []
        ranked_at = perf_counter()
        context = self.context_builder.build(ordered)
        gate = relevance_gate(question, context, ordered, self.store.lexical.postings, self.config.min_similarity)
        trace = {"question":question, "config":self.config.to_dict(), "plan":plan.to_dict(),
                 "candidates":raw, "reranked_candidates":[c.to_dict() for c in ordered],
                 "sources":context.sources, "context_characters":context.characters,
                 "gate_passed_by":gate, "messages":[], "answer":None,
                 "timings_ms":{"retrieval":round((retrieved_at-started)*1000,2),
                               "reranking":round((ranked_at-retrieved_at)*1000,2),
                               "context":round((perf_counter()-ranked_at)*1000,2)}}
        return trace, context

    def search(self, question):
        trace, _ = self.retrieve(question)
        return trace

    def ask(self, question):
        trace, context = self.retrieve(question)
        if not trace["gate_passed_by"]:
            answer = Answer(ABSTENTION, self.config.generator, None, True, "relevance_gate", True)
        else:
            trace["messages"] = context.messages(trace["question"])
            start = perf_counter()
            text = self.generator.generate(trace["question"], context)
            trace["timings_ms"]["generation"] = round((perf_counter()-start)*1000,2)
            answer = validate_answer(text, self.config)
            if not answer.abstained:
                labels = citation_labels(text)
                answer.citation_valid = bool(labels) and labels <= {s["label"] for s in context.sources}
                if not answer.citation_valid:
                    answer.warning = "Missing or unknown source labels. Check the answer against the excerpts."
        trace["answer"] = answer.to_dict()
        return trace
