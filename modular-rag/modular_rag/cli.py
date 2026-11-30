import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

from .config import Config
from .environment import load_project_env
from .evaluation import evaluate
from .pipeline import Pipeline
from .store import DocumentStore

ROOT = Path(__file__).resolve().parent.parent


def parser():
    result = argparse.ArgumentParser(description="Modular university handbook RAG")
    commands = result.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=ROOT/"data/documents")
    common.add_argument("--index-dir", type=Path, default=ROOT/"storage/index")
    common.add_argument("--output", type=Path)
    common.add_argument("--config", type=Path, help="JSON module/settings configuration")
    index = commands.add_parser("index", parents=[common])
    index.add_argument("--chunk-size", type=int, default=160)
    index.add_argument("--overlap", type=int, default=32)
    commands.add_parser("inspect", parents=[common])
    evaluation = commands.add_parser("evaluate", parents=[common])
    evaluation.add_argument("--questions", type=Path, default=ROOT/"data/evaluation.json")
    evaluation.add_argument("--top-k", type=int, default=3, help="Context budget for evaluation; matches Hybrid RAG's default")
    for name in ("search", "ask"):
        p = commands.add_parser(name, parents=[common])
        p.add_argument("question")
        p.add_argument("--router", choices=["adaptive", "semantic", "keyword"])
        p.add_argument("--reranker", choices=["mmr", "identity"])
        p.add_argument("--top-k", type=int)
        p.add_argument("--json", action="store_true")
        if name == "ask":
            p.add_argument("--generator", choices=["openai", "extractive"])
            p.add_argument("--model")
            p.add_argument("--show-prompt", action="store_true")
    return result


def run(args):
    load_project_env()
    cfg = Config.load(args.config)
    updates = {key:getattr(args,key) for key in ("router","reranker","top_k","generator","model") if getattr(args,key,None) is not None}
    if "model" not in updates and os.getenv("OPENAI_MODEL"):
        updates["model"] = os.environ["OPENAI_MODEL"]
    cfg = replace(cfg, **updates)
    if args.command == "index":
        return DocumentStore.build(args.data_dir,args.index_dir,chunk_size=args.chunk_size,overlap=args.overlap).manifest
    store = DocumentStore.load(args.index_dir,args.data_dir)
    if args.command == "inspect":
        return {"manifest":store.manifest,"sample_chunks":[c.to_dict() for c in store.chunks[:3]]}
    if args.command == "evaluate":
        return evaluate(store,cfg,args.questions)
    pipeline = Pipeline(store,cfg)
    return pipeline.ask(args.question) if args.command == "ask" else pipeline.search(args.question)


def display(trace, show_prompt=False):
    lines = [f"Question: {trace['question']}", f"Route: {trace['plan']['route']} — {trace['plan']['reason']}"]
    for step in trace["plan"]["steps"]:
        lines.append(f"  {step['retriever']}: {step['query']}")
    lines.extend([f"Candidates: {len(trace['candidates'])}; context excerpts: {len(trace['sources'])}",
                  f"Reranker: {trace['config']['reranker']}; relevance gate: {trace['gate_passed_by'] or 'abstained'}"])
    if trace["answer"]:
        answer = trace["answer"]
        lines.extend(["",answer["text"]])
        if answer["warning"]:
            lines.append("Warning: "+answer["warning"])
    for s in trace["sources"]:
        lines.append(f"[{s['label']}] {s['source']} > {s['section']} ({s['chunk_id']})")
    if show_prompt:
        lines.extend(["\nExact generator messages:",json.dumps(trace["messages"],indent=2,ensure_ascii=False)])
    return "\n".join(lines)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        if args.command in {"search","ask"} and not args.json:
            print(display(result,getattr(args,"show_prompt",False)))
        else:
            print(json.dumps(result,indent=2,ensure_ascii=False))
        return 0
    except (ValueError,OSError,RuntimeError) as error:
        print(f"Error: {error}",file=sys.stderr)
        return 1
