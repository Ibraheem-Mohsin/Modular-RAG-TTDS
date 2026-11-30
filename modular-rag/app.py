"""Run with: streamlit run app.py"""
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path

import streamlit as st

from modular_rag.config import Config
from modular_rag.environment import load_project_env
from modular_rag.documents import corpus_fingerprint, load_documents
from modular_rag.pipeline import Pipeline
from modular_rag.store import DocumentStore

load_project_env()

ROOT = Path(__file__).resolve().parent
DATA, INDEX = ROOT/"data/documents", ROOT/"storage/index"
st.set_page_config(page_title="Modular RAG", page_icon="🧩", layout="wide")


@st.cache_resource
def resources(manifest_digest, document_digest):
    store = DocumentStore.load(INDEX, DATA)
    pipeline = Pipeline(store)
    return store, pipeline.encoder()


st.title("Modular RAG · University Handbook")
st.write("Inspect the route, selected retrievers, reranking and evidence used to answer a question.")
with st.sidebar:
    st.header("Choose the modules")
    router = st.selectbox("Router", ["adaptive","semantic","keyword"])
    reranker = st.selectbox("Reranker", ["mmr","identity"])
    generator = st.selectbox("Generator", ["openai","extractive"])
    model = os.getenv("OPENAI_MODEL") or "gpt-6-luna"
    if generator == "openai":
        model = st.text_input("OpenAI model", value=model)
        st.caption("GPT-6 Luna uses low reasoning. Your question and excerpts are sent to OpenAI; API credits are required.")
    top_k = st.slider("Maximum context excerpts", 1, 8, 4)
    mmr = st.slider("MMR relevance weight", 0.1, 1.0, 0.8, 0.1)
    threshold = st.slider("Minimum semantic relevance", 0.0, 0.8, 0.3, 0.05)
    if st.button("Build / rebuild index", type="primary"):
        try:
            with st.spinner("Processing the collection…"):
                DocumentStore.build(DATA, INDEX)
            resources.clear()
            st.session_state.pop("result", None)
            st.success("Index ready.")
        except (ValueError,OSError,RuntimeError) as error:
            st.error(str(error))

if not (INDEX/"manifest.json").exists():
    st.info("Click Build / rebuild index. First use downloads the small embedding model.")
    st.stop()
try:
    docs = load_documents(DATA)
    store, encoder = resources(sha256((INDEX/"manifest.json").read_bytes()).hexdigest(), corpus_fingerprint(docs))
except (ValueError,OSError,RuntimeError) as error:
    st.error(str(error))
    st.stop()

for column, title, value in zip(st.columns(3), ["Documents","Chunks","Vector dimensions"],
                               [store.manifest["document_count"],store.manifest["chunk_count"],store.manifest["dimensions"]]):
    column.metric(title,value)
with st.form("ask_form"):
    question = st.text_input("Ask the handbook", value="Can I withdraw in week six, and would any tuition be refunded?")
    submitted = st.form_submit_button("Run pipeline", type="primary")
if submitted:
    st.session_state.pop("result",None)
    try:
        cfg = Config(router=router,reranker=reranker,generator=generator,top_k=top_k,
                     mmr_lambda=mmr,min_similarity=threshold,model=model)
        with st.spinner("Running the configured modules…"):
            result = Pipeline(store,cfg,encoder=encoder).ask(question)
        st.session_state["result"] = result
    except (ValueError,OSError,RuntimeError) as error:
        st.error(str(error))

answer_tab, route_tab, retrieval_tab, data_tab, prompt_tab = st.tabs(
    ["Answer & sources","Pipeline decisions","Candidates & reranking","Document processing","Prompt & export"])
result = st.session_state.get("result")
with answer_tab:
    if result:
        answer = result["answer"]
        model_label = f" · {answer['model']}" if answer["model"] else ""
        st.caption(f"{result['question']} · {answer['generator']}{model_label}")
        st.markdown(answer["text"])
        if answer["warning"]:
            st.warning(answer["warning"])
        if answer["abstained"]:
            abstention_message = f"**Abstained by**: {answer['abstained_by']}"
            if answer["abstained_by"] == "relevance_gate":
                abstention_message += " because :red[**minimum similarity threshold**] was not met."
            st.info(abstention_message)
        if answer["generator"] == "extractive":
            st.info("Evidence preview only. OpenAI mode produces a generated answer.")
        for source in result["sources"]:
            with st.expander(f"[{source['label']}] {source['title']} · {source['section']}"):
                st.write(source["text"])
                st.caption(source["source"]+" · "+source["chunk_id"])
    else:
        st.write("Submit a question to run the pipeline.")
with route_tab:
    if result:
        st.json(result["plan"])
        st.write("Relevance gate:",result["gate_passed_by"] or "abstained")
        st.write("Context characters:",result["context_characters"])
        st.json(result["config"])
        st.json(result["timings_ms"])
with retrieval_tab:
    st.caption("Candidate raw scores belong to individual retrievers. MMR scores are not confidence probabilities.")
    if result:
        for column,key in zip(st.columns(2),["candidates","reranked_candidates"]):
            with column:
                st.subheader(key.replace("_"," ").title())
                for rank,hit in enumerate(result[key],1):
                    with st.expander(f"{rank}. {hit['chunk']['source']} · {hit['chunk']['section']}"):
                        st.write(hit["chunk"]["text"])
                        st.json({k:v for k,v in hit.items() if k!="chunk"})
with data_tab:
    st.json(store.manifest)
    source = st.selectbox("Inspect document",[d.source for d in docs])
    st.text(next(d.text for d in docs if d.source==source))
    st.json([c.to_dict() for c in store.chunks if c.source==source])
with prompt_tab:
    if result:
        st.caption("Messages are sent only in OpenAI mode when the gate passes. Extractive mode constructs the same context without calling an LLM.")
        st.json(result["messages"])
        import json
        st.download_button("Download trace JSON",json.dumps(result,indent=2),file_name="modular-rag-trace.json",mime="application/json")
