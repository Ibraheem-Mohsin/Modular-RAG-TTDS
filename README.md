# Modular RAG: University Handbook Assistant

A standalone **Modular Retrieval-Augmented Generation** implementation with
replaceable routing, retrieval, reranking, context-building and generation stages.
The default answer generator uses the **OpenAI Responses API, GPT-6 Luna, low
reasoning**. A local extractive preview runs without an API key.

The project includes a CLI, Streamlit demo, configuration profiles, original
handbook documents, labeled evaluation questions, tests and actual local traces.




## Collection and dependencies

`data/documents/` contains ten Northbridge University handbook
documents and all its rules and policies.

Use **Python 3.11–3.12**; Python 3.12 is tested. The Python dependencies are
listed with pinned versions in `requirements.txt` and declared identically in
`pyproject.toml`: NumPy 1.26.4, Sentence Transformers 5.7.0, Transformers 4.57.6,
SciPy 1.17.1, scikit-learn 1.8.0 and Streamlit 1.67.0. PyTorch is explicitly pinned to 2.2.2 for Intel macOS compatibility.

MiniLM embedding inference runs locally on the CPU. It is the same pinned model
as Hybrid RAG, not a local chat model. The first setup needs internet access to
download Python packages and embedding weights. API generation requires an
OpenAI API key, internet access and API credits. API calls use Python's standard
HTTP library, so a separate OpenAI SDK is unnecessary.

The dependency pins retain **Torch 2.2.2 for Intel macOS** and use the
requested **Transformers 4.57.6**, with **Sentence Transformers 5.7.0**.
Hugging Face Hub is pinned to **0.36.2** because Transformers 4.57.6 requires
Hub below 1.0. Sentence Transformers 6.3.0 requires Transformers 5.x, so 5.7.0
is used for this 4.57 setup. **Streamlit 1.67.0**, packaging 26.1 and
python-dotenv 1.2.2 remain unchanged.

Two compatibility pins are essential: **NumPy 1.26.4**, because the Torch 2.2.2
NumPy bridge fails with NumPy 2, and **PyArrow 25.0.1**, because PyArrow 26 requires
NumPy 2 even though this conditional requirement is absent from its package
metadata. SciPy 1.17.1 and scikit-learn 1.8.0 support NumPy 1.26.4. Use Python
3.11 or 3.12.

This combination was checked on Python 3.12 / Intel macOS with real MiniLM
indexing and retrieval, mocked API generation, and Streamlit app startup and
question submission. No paid API requests were made. Earlier saved verification
artifacts describe the previous dependency versions.

Sources: [Transformers 4.57.6 requirements](https://pypi.org/pypi/transformers/4.57.6/json),
[Sentence Transformers 5.7.0 requirements](https://pypi.org/pypi/sentence-transformers/5.7.0/json),
[Streamlit 1.67.0 requirements](https://pypi.org/pypi/streamlit/1.67.0/json), and
[PyArrow's NumPy compatibility boundary](https://github.com/apache/arrow/issues/53954).

## Setup and execution

Run from this repository's root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m modular_rag index
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate
with `.venv\Scripts\Activate.ps1`. Python 3.11 can also be used.

### Inspect document processing and indexing

```bash
python -m modular_rag inspect
```

The loader accepts recursive UTF-8 `.md` and `.txt` files, normalizes Unicode and
whitespace, and splits at Markdown headings. Default chunk windows hold up to
160 body tokens with 32-token overlap, reserving space for the title, heading and
special tokens. Short sections remain single chunks. Tokenizer character offsets
preserve source text; the full encoder input is checked against its token limit.

Embeddings use `sentence-transformers/all-MiniLM-L6-v2`, revision
`c9745ed1d9f207416be6d2e6f8de32d1f16199bf`, and have 384 dimensions. Document
and question encoding use `encode_document` and `encode_query` respectively.

The generated `storage/index/` holds `chunks.json`, `lexical.json`, `vectors.npy`
and `manifest.json`. The manifest records the Modular RAG family, schema version,
lexical tokenizer version, model revision, corpus fingerprint and file checksums.
Arrays load without pickle. A Hybrid RAG index is intentionally rejected: rebuild
this project's own index. Rebuild after changing documents or chunk settings.
Use one index writer at a time.

### Retrieve and inspect the selected route

```bash
python -m modular_rag search "What does LIB-204 say?"
python -m modular_rag search "How can I recover access to my university account after losing my authentication phone?"
python -m modular_rag search "Can I withdraw in week six, and would any tuition be refunded?" --json
```

These illustrate keyword, semantic and multi-query routing. The JSON trace shows
the plan, per-candidate retriever/query/rank/raw score, reranked candidates, selected
sources, gate decision and stage timings. Search does not call an LLM.

### Generate answers using your API key

Create a key in your [OpenAI API dashboard](https://platform.openai.com/api-keys).
The CLI and web demo automatically load `.env` from this repository's root.
A blank `.env` has been provided in this local folder; add your key there.

```bash
cp .env.example .env
```

On PowerShell use `Copy-Item .env.example .env`. Edit `.env`:

```dotenv
OPENAI_API_KEY=your-api-key
OPENAI_MODEL=gpt-6-luna
```

Then run the command below; no `export` is required. A running Streamlit demo
picks up `.env` edits on the next question, so no restart is needed.

```bash
python -m modular_rag ask "Can I withdraw in week six, and would any tuition be refunded?" --show-prompt
```

Alternatively, set the key in your terminal with `export OPENAI_API_KEY="your-api-key"`.
PowerShell equivalent:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
python -m modular_rag ask "What are the CS-301 prerequisites?"
```

The generator sends the question and selected excerpts to OpenAI and requests
answers with labels such as `[S1]`. GPT-6 Luna uses `reasoning.effort: low` and a
1,200-token output budget, including reasoning. Incomplete responses produce an
error, rather than displaying partial text. `max_output_tokens` can be increased
in a configuration file. Requests set `store: false` and use a 60-second timeout.
No sampling override is sent. Other selected models use their own reasoning
defaults; verify their parameter support before switching.


Save a real API trace with:

```bash
python -m modular_rag ask "What are the CS-301 prerequisites?" --output examples/answer.api.actual.json
```

### Interactive demo

```bash
streamlit run app.py
```

Open the local URL, build the index if needed, configure `OPENAI_API_KEY` in
`.env` or the environment (or choose the extractive generator), and run a question. The five tabs show answers and evidence,
pipeline decisions, candidate/reranking details, document processing and prompts.
The sidebar switches modules without editing the pipeline. Downloaded trace JSON
includes the run's actual settings and excludes credentials.

## Modules and configuration

| Contract | Included implementations | Purpose |
| --- | --- | --- |
| `Router.plan` | `AdaptiveRouter`, `FixedRouter` | Choose queries and retrievers |
| `Retriever.retrieve` | `KeywordRetriever`, `SemanticRetriever` | Return candidates and provenance |
| `Reranker.rank` | `MMRReranker`, `IdentityReranker` | Order the annotated candidate pool |
| `ContextBuilder.build` | `BudgetContextBuilder` | Choose complete excerpts within limits |
| `Generator.generate` | `OpenAIGenerator`, `ExtractiveGenerator` | Produce response text |

`configs/adaptive.json` lists the defaults. `configs/semantic.json` and
`configs/keyword.json` force one retriever and disable reranking. Try:

```bash
python -m modular_rag search "CS-301 project requirements" --config configs/semantic.json
python -m modular_rag search "CS-301 project requirements" --config configs/keyword.json
python -m modular_rag ask "How long is a laptop loan?" --router semantic --reranker identity --generator extractive
```

CLI flags override file settings; `--model` overrides the existing environment
`OPENAI_MODEL`, then the project `.env` value, then the configuration model. All options follow the subcommand. Router,
reranker and generator names are validated; unknown configuration fields fail.

The adaptive router is a deterministic heuristic, not an LLM classifier. It
treats a question as multi-part in three cases: separate questions ("What is X?
When is Y?"); a coordinating `and`, `but` or `also` followed by a question word or
auxiliary ("..., and would any tuition be refunded?"); or an `and` joining a clause
with a known code to a substantial topic without one ("the CS-301 prerequisites
and the late submission penalty for coursework"). A plain `and` inside one
question ("I lost my phone and cannot sign in", "terms and conditions") does not
split. A multi-part question retrieves the original question semantically plus
at most two clause queries; later clauses join the second. Each part containing a
known code uses keyword retrieval; other parts use semantic retrieval. Each
candidate's similarity is measured against the whole question and against the
clause that retrieved it, and the better match (recorded as `cosine_query`) is used
for reranking and the relevance gate, so evidence for the second part is not
marked down. Otherwise a known code selects keyword retrieval,
and a natural-language question selects semantic retrieval. It does not perform
general-purpose logical decomposition or resolve references across fragments.

BM25 uses positive IDF, `k1=1.2` and `b=0.75`. Codes are whole terms; queries such
as `CS 301` merge to a code only when that code is indexed. Write document codes
with a hyphen. Semantic retrieval scans normalized vectors by cosine similarity.
The union keeps at most ten candidates per retrieval step by default, deduplicated
by chunk ID. It preserves each contributing query and its original score.

Before reranking, candidates receive cosine relevance to the original question.
A matching policy identifier adds a 0.25 relevance bonus, capped at 1. MMR then
selects iteratively using:

```text
lambda * relevance(candidate)
  - (1 - lambda) * max cosine(candidate, previously selected candidate)
```

Negative redundancy is clipped to zero; default `lambda` is 0.8. This is an
embedding-based MMR reranker with an identifier bonus, not a cross-encoder or LLM
judge. It reuses the existing vectors and downloads no additional reranking model.
Identity reranking preserves candidate order. Even keyword-only retrieval still
uses a query embedding to annotate relevance for the gate; it does not run a dense
search over the collection.

The context builder keeps up to four excerpts, at most two per source document,
within a 10,000-character serialized-excerpt budget. It skips oversized excerpts
and tries later candidates; it does not cut facts mid-sentence. Titles and headings
are included. These caps can exclude useful information, so adjust them for broader
questions. The gate considers only excerpts actually selected for the context:
cosine >=0.30 or an exact matching policy code permits generation. These are
heuristics, not confidence probabilities or guarantees of answerability.

### Replace a module in Python

```python
from modular_rag.pipeline import Pipeline
from modular_rag.routing import Plan, Step

class MyRouter:
    def plan(self, question, vocabulary):
        return Plan("custom", "My retrieval policy", [Step("semantic", question)])

# store is a DocumentStore loaded from this repository's index.
pipeline = Pipeline(store, router=MyRouter())
trace = pipeline.search("How long can I borrow a laptop?")
```

The constructor also accepts `retrievers`, `reranker`, `context_builder`,
`generator` and `encoder`. Custom rerankers reorder the supplied annotated
candidates; context builders select excerpts from them. Explicit registry names
avoid importing arbitrary classes from an untrusted JSON config.
