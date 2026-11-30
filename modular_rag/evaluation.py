"""Evaluate the actual context excerpts, not just the larger candidate pool."""

from dataclasses import replace
import json
from pathlib import Path
from .pipeline import Pipeline


def evaluate(store, config, questions_path: Path, encoder=None):
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    positives = [q for q in questions if q["expected_sources"]]
    if not positives:
        raise ValueError("Evaluation requires answerable questions.")
    profiles = {"modular":config, "semantic_baseline":replace(config, router="semantic", reranker="identity"),
                "keyword_baseline":replace(config, router="keyword", reranker="identity")}
    results = {}
    shared_encoder = encoder
    for name, cfg in profiles.items():
        pipeline = Pipeline(store, cfg, encoder=shared_encoder)
        totals = {"hit_at_k":0.0, "recall_at_k":0.0, "mrr_at_k":0.0}
        details, negative, stopped = [], [], []
        for item in questions:
            trace = pipeline.search(item["question"])
            sources = list(dict.fromkeys(s["source"] for s in trace["sources"]))
            expected = set(item["expected_sources"])
            row = {"id":item["id"], "question":item["question"], "route":trace["plan"]["route"],
                   "retrieved_sources":sources, "expected_sources":sorted(expected),
                   "gate_passed_by":trace["gate_passed_by"]}
            details.append(row)
            if expected:
                overlap = expected & set(sources)
                totals["hit_at_k"] += bool(overlap)
                totals["recall_at_k"] += len(overlap)/len(expected)
                totals["mrr_at_k"] += next((1/r for r,s in enumerate(sources,1) if s in expected),0)
                if not trace["gate_passed_by"]:
                    stopped.append(row)
            else:
                negative.append(row)
        shared_encoder = pipeline._encoder or shared_encoder
        results[name] = {"config":cfg.to_dict(), "metrics":{k:round(v/len(positives),4) for k,v in totals.items()},
                         "positive_gate_abstentions":stopped, "negative_gate_checks":negative, "details":details}
    return {"positive_questions":len(positives), "negative_questions":len(questions)-len(positives),
            "top_k":config.top_k, "results":results,
            "note":"Document-level metrics on selected context. Same authored questions as Hybrid RAG. Baselines use the same source cap/context budget. No LLM calls or answer-accuracy measurement."}
