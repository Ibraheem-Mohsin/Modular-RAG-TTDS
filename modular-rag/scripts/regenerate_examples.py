"""Regenerate every saved example artifact and the DEMO.md figures in one run.

Run from the repository root after installing the project. The script needs the
embedding model (downloaded on first use) but no OpenAI API key:

    python scripts/regenerate_examples.py            # artifacts, figures and tests
    python scripts/regenerate_examples.py --skip-tests

It rebuilds storage/index, writes examples/index.actual.json, the four route
traces (keyword, semantic, multi_query, negative) and evaluation.actual.json from
that index, rewrites the generated block in examples/DEMO.md from those files,
and (unless --skip-tests) runs the full suite including the real-encoder tests
and updates verification.actual.json. Everything comes from the same run.
"""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modular_rag import cli  # noqa: E402

EXAMPLES = ROOT / "examples"
DEMO = EXAMPLES / "DEMO.md"
TRACES = {
    "keyword": "What does LIB-204 say?",
    "semantic": "How can I recover access to my university account after losing my authentication phone?",
    "multi_query": "Can I withdraw in week six, and would any tuition be refunded?",
    "negative": "Who won the 2022 FIFA World Cup?",
}
DEPENDENCIES = ["numpy", "sentence-transformers", "transformers", "torch", "scipy",
                "scikit-learn", "streamlit", "pytest"]
TEST_COMMAND = ["-m", "pytest", "-q", "-p", "no:cacheprovider"]


def run_cli(*argv):
    print(f"\n$ python -m modular_rag {' '.join(argv)}", flush=True)
    if cli.main(list(argv)) != 0:
        raise SystemExit(f"Command failed: {' '.join(argv)}")


def load(name):
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def replace_block(text, name, body):
    pattern = re.compile(rf"(<!-- generated:{name}:start -->\n).*?(\n<!-- generated:{name}:end -->)", re.S)
    if not pattern.search(text):
        raise SystemExit(f"DEMO.md is missing the generated:{name} markers.")
    return pattern.sub(lambda m: m.group(1) + body + m.group(2), text)


def update_demo():
    report = load("evaluation.actual.json")
    results, k = report["results"], report["top_k"]
    candidate_k = results["modular"]["config"]["candidate_k"]
    rows = "\n".join(f"| {name} | {r['metrics']['hit_at_k']:.4f} | {r['metrics']['recall_at_k']:.4f} | "
                     f"{r['metrics']['mrr_at_k']:.4f} |" for name, r in results.items())
    modular = results["modular"]
    if modular["metrics"]["recall_at_k"] == 1:
        recall = (f"The modular run selected all labeled source documents within the {k}-excerpt\n"
                  "context budget.")
    else:
        missed = [d["id"] for d in modular["details"]
                  if d["expected_sources"] and not set(d["expected_sources"]) <= set(d["retrieved_sources"])]
        recall = (f"The modular run missed labeled source documents within the {k}-excerpt context\n"
                  f"budget for: {', '.join(missed)}.")
    stopped = ", ".join(f"{name} {len(r['positive_gate_abstentions'])}" for name, r in results.items())
    body = (f"The actual evaluation uses {report['positive_questions']} answerable and "
            f"{report['negative_questions']} negative questions, {k} selected context excerpts, "
            f"{candidate_k} candidates per retrieval step and the pinned MiniLM model.\n\n"
            f"| Configuration | Hit@{k} | Document Recall@{k} | Document MRR@{k} |\n"
            "| --- | ---: | ---: | ---: |\n"
            f"{rows}\n\n{recall}\nAnswerable questions stopped by the relevance gate: {stopped}.")
    DEMO.write_text(replace_block(DEMO.read_text(encoding="utf-8"), "evaluation", body), encoding="utf-8")
    print(f"\nUpdated generated figures in {DEMO.relative_to(ROOT)}")


def run_tests():
    print(f"\n$ RUN_INTEGRATION=1 python {' '.join(TEST_COMMAND)}", flush=True)
    result = subprocess.run([sys.executable, *TEST_COMMAND], cwd=ROOT,
                            env={**os.environ, "RUN_INTEGRATION": "1"}, capture_output=True, text=True)
    print(result.stdout[-2000:], result.stderr[-2000:], sep="")
    summary = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    counts = {name: int(n) for n, name in re.findall(r"(\d+) (passed|failed|skipped|errors?)", summary)}
    if result.returncode != 0:
        raise SystemExit("Tests failed; verification.actual.json was not updated.")
    return counts


def write_verification(counts):
    path = EXAMPLES / "verification.actual.json"
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    manifest = load("index.actual.json")
    versions = {}
    for name in DEPENDENCIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    record.update({
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_version": metadata.version("university-modular-rag") if _installed() else record.get("project_version"),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "dependencies": versions,
        "index_family": manifest["family"],
        "index_schema_version": manifest["schema_version"],
        "tokenizer_version": manifest["tokenizer_version"],
        "tests": {"passed": counts.get("passed", 0), "failed": counts.get("failed", 0),
                  "skipped": counts.get("skipped", 0),
                  "command": "RUN_INTEGRATION=1 python " + " ".join(TEST_COMMAND)},
        "regenerated_by": "scripts/regenerate_examples.py",
    })
    # Manual checks are carried over, never re-claimed: say so explicitly.
    if "setup_checks" in record or "ui_checks" in record:
        record["manual_checks_note"] = ("setup_checks and ui_checks come from an earlier manual run; "
                                        "this script did not re-run them.")
    comparison = record.get("dataset_comparison")
    if comparison and "sha256" in comparison:
        current = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in comparison["sha256"]}
        if current != comparison["sha256"]:
            comparison.update({"sha256": current, "matches_hybrid_documents": None,
                               "matches_hybrid_questions": None,
                               "note": "Data changed since the last comparison; re-check against Hybrid RAG."})
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path.relative_to(ROOT)}")


def _installed():
    try:
        metadata.version("university-modular-rag")
        return True
    except metadata.PackageNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-tests", action="store_true",
                        help="Do not run the test suite or update verification.actual.json")
    args = parser.parse_args()
    os.chdir(ROOT)

    run_cli("index", "--output", str(EXAMPLES / "index.actual.json"))
    for name, question in TRACES.items():
        run_cli("ask", question, "--generator", "extractive", "--output", str(EXAMPLES / f"{name}.actual.json"))
    for name, route in (("keyword", "keyword"), ("semantic", "semantic"), ("multi_query", "multi_query")):
        if load(f"{name}.actual.json")["plan"]["route"] != route:
            raise SystemExit(f"The {name} example no longer takes the {route} route.")
    if load("negative.actual.json")["answer"]["abstained_by"] != "relevance_gate":
        raise SystemExit("The negative example was not stopped by the relevance gate.")
    run_cli("evaluate", "--output", str(EXAMPLES / "evaluation.actual.json"))

    update_demo()
    if not args.skip_tests:
        write_verification(run_tests())
    print("\nDone. Review the changes in examples/ before committing.")


if __name__ == "__main__":
    main()
