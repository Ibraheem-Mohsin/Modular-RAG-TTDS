# Demonstration walkthrough

Run these commands from the repository root after setup in the main README.
The included artifacts are real local retrieval/extractive traces. No live
OpenAI-generated answer is bundled; configure your own key for that step.

## 1. Show processing and the independent index

```bash
python -m modular_rag index
python -m modular_rag inspect
```

Open `data/README.md` and a handbook document. Explain that these are the same
fictional documents and labeled questions as Hybrid RAG, copied into this project.
Show the source-aware chunks, tokenizer offsets, BM25 postings, vector dimensions,
corpus fingerprint and file checksums. The actual run indexed 10 documents into
30 chunks with 384-dimensional vectors. The index has its own Modular RAG family
and tokenizer version; it does not load the Hybrid RAG storage directory.

## 2. Show that the router changes execution

```bash
python -m modular_rag search "What does LIB-204 say?"
python -m modular_rag search "How can I recover access to my university account after losing my authentication phone?"
python -m modular_rag search "Can I withdraw in week six, and would any tuition be refunded?" --json
```

The first route uses keyword retrieval. The second uses semantic retrieval.
The third retains the original question and adds clause queries. Show the plan,
the original retriever scores, deduplicated candidates, reranking scores and final
context. This is different from always running two retrievers and fusing ranks.

Compare modules without changing the collection:

```bash
python -m modular_rag search "CS-301 project requirements" --config configs/keyword.json
python -m modular_rag search "CS-301 project requirements" --config configs/semantic.json
python -m modular_rag search "CS-301 project requirements" --config configs/adaptive.json
```

The JSON profiles choose different routers and rerankers. Python constructor
injection can replace the stage implementations themselves. The tests include
an injected router/reranker and verify that execution follows those replacements.

## 3. Demonstrate answer generation

Add `OPENAI_API_KEY` to the project-root `.env` (or set it in the environment)
as described in the README, then run:

```bash
python -m modular_rag ask "Can I withdraw in week six, and would any tuition be refunded?" --show-prompt --output examples/answer.api.actual.json
```

Expected factual result: course withdrawal is permitted until the end of week
eight, while tuition refunds end after week four. Week-six withdrawal therefore
qualifies for no tuition refund. The registration and fees documents establish
the two parts. Inspect the actual LLM output against the excerpts rather than
assuming valid citation labels prove factual correctness.

The model is GPT-6 Luna with low reasoning. The trace shows the model, module
settings, route, source labels and exact messages; credentials are excluded.
The API answer's wording may vary. Incomplete responses produce an error.

To preview without calling an LLM:

```bash
python -m modular_rag ask "Can I withdraw in week six, and would any tuition be refunded?" --generator extractive
```

This preview quotes source sentences and is explicitly labeled as extractive.
It demonstrates the pipeline but is not the assignment's LLM-generation step.

## 4. Show abstention

```bash
python -m modular_rag ask "Who won the 2022 FIFA World Cup?" --generator extractive
```

The real run was stopped by the relevance gate. The same gate runs before the
API generator, so a stopped question does not need an API key. The threshold and
identifier rule are heuristics: they do not reliably detect every unanswerable
question. The system also instructs the LLM to decline unsupported questions.

## 5. Show the actual evaluation and tests

```bash
python -m modular_rag evaluate
python -m pytest -q
RUN_INTEGRATION=1 python -m pytest -q
```

<!-- generated:evaluation:start -->
The actual evaluation uses 16 answerable and 2 negative questions, 3 selected context excerpts, 10 candidates per retrieval step and the pinned MiniLM model.

| Configuration | Hit@3 | Document Recall@3 | Document MRR@3 |
| --- | ---: | ---: | ---: |
| modular | 1.0000 | 1.0000 | 0.9688 |
| semantic_baseline | 0.9375 | 0.9375 | 0.9062 |
| keyword_baseline | 0.9375 | 0.9375 | 0.9375 |

The modular run selected all labeled source documents within the 3-excerpt
context budget.
Answerable questions stopped by the relevance gate: modular 0, semantic_baseline 1, keyword_baseline 0.
<!-- generated:evaluation:end -->

Read the full per-question rankings and gate outcomes in
`evaluation.actual.json`; the keyword and semantic baselines do not always return
the same sources. This tiny, authored benchmark does not establish general model
quality or universal superiority. It measures retrieval/context selection and
uses no paid API calls. The baseline profiles share the same source cap and
character budget; the adaptive route can issue more queries per question.

## Saved files

- `index.actual.json`: actual indexing metadata.
- `keyword.actual.json`: known-identifier route with a cited extractive preview.
- `semantic.actual.json`: natural-language semantic route.
- `multi_query.actual.json`: multi-query route and evidence from two documents.
- `negative.actual.json`: a question stopped by the gate.
- `evaluation.actual.json`: full metrics and per-question/gate outcomes.

Regenerate all of these, the figures between the `generated` markers above and
`verification.actual.json` in one run (requires the embedding model; no API key):

```bash
python scripts/regenerate_examples.py
```
- `verification.actual.json`: test/runtime record and verification limits.

For an interactive presentation, run `streamlit run app.py`. Select OpenAI to
show LLM generation, or extractive to inspect the local pipeline without a key.
