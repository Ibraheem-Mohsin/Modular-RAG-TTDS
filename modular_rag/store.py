"""Shared indexed collection; no retrieval policy or generator lives here."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .documents import Chunk, chunk_documents, corpus_fingerprint, load_documents
from .embeddings import SentenceEncoder
from .lexical import BM25

SCHEMA = 1
TOKENIZER_VERSION = "whole-code-v4"
FILES = ("chunks.json", "lexical.json", "vectors.npy")


class DocumentStore:
    def __init__(self, chunks, vectors, lexical, manifest):
        self.chunks, self.vectors, self.lexical, self.manifest = chunks, vectors, lexical, manifest

    @classmethod
    def build(cls, data_dir: Path, index_dir: Path, encoder=None, chunk_size=160, overlap=32):
        documents = load_documents(data_dir)
        encoder = encoder or SentenceEncoder()
        chunks = chunk_documents(documents, encoder.tokenizer, encoder.max_sequence_length, chunk_size, overlap)
        vectors = np.asarray(encoder.documents([c.search_text for c in chunks]), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or not np.isfinite(vectors).all():
            raise ValueError("Invalid document embeddings.")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("Zero document embedding.")
        vectors = vectors / norms
        lexical = BM25.build([c.search_text for c in chunks])
        manifest = {"family": "modular-rag", "schema_version": SCHEMA, "tokenizer_version": TOKENIZER_VERSION,
                    "model_id": encoder.model_id, "model_revision": encoder.revision,
                    "created_at": datetime.now(timezone.utc).isoformat(), "document_count": len(documents),
                    "chunk_count": len(chunks), "dimensions": vectors.shape[1], "chunk_size": chunk_size,
                    "overlap": overlap, "max_sequence_length": encoder.max_sequence_length,
                    "corpus_fingerprint": corpus_fingerprint(documents), "sources": [d.source for d in documents]}
        index_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=index_dir.parent) as temp:
            staging = Path(temp)
            (staging/"chunks.json").write_text(json.dumps([c.to_dict() for c in chunks], indent=2), encoding="utf-8")
            (staging/"lexical.json").write_text(json.dumps(lexical.to_dict()), encoding="utf-8")
            np.save(staging/"vectors.npy", vectors, allow_pickle=False)
            manifest["checksums"] = {name: sha256((staging/name).read_bytes()).hexdigest() for name in FILES}
            (staging/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            for name in (*FILES, "manifest.json"):
                os.replace(staging/name, index_dir/name)
        return cls(chunks, vectors, lexical, manifest)

    @classmethod
    def load(cls, index_dir: Path, data_dir: Path):
        try:
            manifest = json.loads((index_dir/"manifest.json").read_text(encoding="utf-8"))
            if (manifest["family"], manifest["schema_version"], manifest["tokenizer_version"]) != ("modular-rag", SCHEMA, TOKENIZER_VERSION):
                raise ValueError("Incompatible index. Rebuild with 'python -m modular_rag index'.")
            for name in FILES:
                if sha256((index_dir/name).read_bytes()).hexdigest() != manifest["checksums"][name]:
                    raise ValueError("Index checksum mismatch. Rebuild the index.")
            if corpus_fingerprint(load_documents(data_dir)) != manifest["corpus_fingerprint"]:
                raise ValueError("Documents changed. Rebuild the index.")
            chunks = [Chunk(**item) for item in json.loads((index_dir/"chunks.json").read_text(encoding="utf-8"))]
            lexical = BM25(**json.loads((index_dir/"lexical.json").read_text(encoding="utf-8")))
            vectors = np.load(index_dir/"vectors.npy", allow_pickle=False)
            if vectors.shape != (len(chunks), manifest["dimensions"]) or len(lexical.lengths) != len(chunks):
                raise ValueError("Inconsistent index dimensions. Rebuild the index.")
            if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
                raise ValueError("Invalid stored embeddings. Rebuild the index.")
            return cls(chunks, vectors, lexical, manifest)
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"Missing or invalid index at {index_dir}. Run 'python -m modular_rag index'.") from error
