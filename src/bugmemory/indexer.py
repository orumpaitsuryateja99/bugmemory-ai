"""Rebuildable local ChromaDB (dense) and BM25 (keyword) indexer for BugMemory AI."""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import re
import time
from typing import Any, Protocol

import chromadb
from rank_bm25 import BM25Okapi

from bugmemory.chunker import build_chunks_from_db
from bugmemory.config import Settings
from bugmemory.schemas import Chunk, IndexSummary

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Deterministic lowercase regex tokenizer shared by BM25 indexing and querying."""
    return _TOKEN_RE.findall(text.lower())


class Embedder(Protocol):
    """Minimal embedding interface so tests can inject a fast offline stub."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one dense float vector per input text."""
        ...


class SentenceTransformerEmbedder:
    """Lazy-loading wrapper around `sentence-transformers` local embedding models."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode a sequence of texts into normalized float vectors."""
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()


class BM25Index:
    """JSON-backed BM25Okapi index that can be rebuilt cleanly from SQLite chunks."""

    def __init__(self, chunks: list[Chunk], tokenized_corpus: list[list[str]]) -> None:
        self.chunks = chunks
        self.tokenized_corpus = tokenized_corpus
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    @classmethod
    def from_chunks(cls, chunks: Sequence[Chunk]) -> "BM25Index":
        """Build a new in-memory BM25Index from Chunk objects."""
        chunk_list = list(chunks)
        corpus = [tokenize(chunk.text) for chunk in chunk_list]
        return cls(chunks=chunk_list, tokenized_corpus=corpus)

    def save(self, path: Path) -> None:
        """Persist chunks and tokenized corpus as UTF-8 JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks": [chunk.model_dump() for chunk in self.chunks],
            "tokenized_corpus": self.tokenized_corpus,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        """Load a persisted BM25 index JSON file back into memory."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk.model_validate(item) for item in raw.get("chunks", [])]
        corpus = [list(tokens) for tokens in raw.get("tokenized_corpus", [])]
        return cls(chunks=chunks, tokenized_corpus=corpus)

    def get_scores(self, query: str) -> list[float]:
        """Score every indexed chunk against the tokenized query."""
        if not self._bm25 or not self.chunks:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return [0.0] * len(self.chunks)
        raw_scores = self._bm25.get_scores(query_tokens)
        return [float(score) for score in raw_scores]


def _chunk_metadata(chunk: Chunk) -> dict[str, Any]:
    """Convert a Chunk into ChromaDB-compatible flat metadata."""
    return {
        "issue_id": chunk.issue_id,
        "issue_number": chunk.issue_number,
        "source_type": chunk.source_type,
        "comment_id": chunk.comment_id if chunk.comment_id is not None else -1,
        "url": chunk.url,
        "title": chunk.title,
    }


def rebuild_chroma_index(
    chunks: Sequence[Chunk],
    *,
    chroma_path: Path,
    collection_name: str,
    embedder: Embedder,
    batch_size: int = 64,
) -> None:
    """Drop and recreate the persistent ChromaDB collection from the given chunks."""
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_path))

    existing = {col.name for col in client.list_collections()}
    if collection_name in existing:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    chunk_list = list(chunks)
    for start in range(0, len(chunk_list), batch_size):
        batch = chunk_list[start : start + batch_size]
        texts = [c.text for c in batch]
        embeddings = embedder.embed(texts)
        collection.add(
            ids=[c.chunk_id for c in batch],
            documents=texts,
            embeddings=embeddings,
            metadatas=[_chunk_metadata(c) for c in batch],
        )


def rebuild_indexes(
    *,
    db_path: Path,
    chroma_path: Path,
    bm25_index_path: Path,
    collection_name: str = "bugmemory_chunks",
    embedder: Embedder | None = None,
    embedding_model: str = "all-MiniLM-L6-v2",
    max_chars: int = 1200,
    overlap_chars: int = 150,
    batch_size: int = 64,
) -> IndexSummary:
    """Read SQLite issues/comments, chunk them, and rebuild ChromaDB + BM25 indexes."""
    started = time.perf_counter()
    issues_read, chunks = build_chunks_from_db(
        db_path=db_path,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )

    active_embedder = embedder or SentenceTransformerEmbedder(model_name=embedding_model)
    rebuild_chroma_index(
        chunks,
        chroma_path=chroma_path,
        collection_name=collection_name,
        embedder=active_embedder,
        batch_size=batch_size,
    )

    bm25_index = BM25Index.from_chunks(chunks)
    bm25_index.save(bm25_index_path)

    elapsed = max(0.0, time.perf_counter() - started)
    return IndexSummary(
        issues_read=issues_read,
        chunks_created=len(chunks),
        chroma_path=str(chroma_path),
        bm25_index_path=str(bm25_index_path),
        duration_seconds=elapsed,
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    """Construct the CLI argument parser for `bugmemory-index`."""
    parser = argparse.ArgumentParser(
        prog="bugmemory-index",
        description="Build rebuildable ChromaDB and BM25 indexes from SQLite.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=settings.db_path,
        help="Path to SQLite database (default: %(default)s).",
    )
    parser.add_argument(
        "--chroma-path",
        type=Path,
        default=settings.chroma_path,
        help="Path to ChromaDB persistent directory (default: %(default)s).",
    )
    parser.add_argument(
        "--collection",
        default=settings.chroma_collection,
        help="ChromaDB collection name (default: %(default)s).",
    )
    parser.add_argument(
        "--bm25-path",
        type=Path,
        default=settings.bm25_index_path,
        help="Path to BM25 JSON index file (default: %(default)s).",
    )
    parser.add_argument(
        "--model",
        default=settings.embedding_model,
        help="SentenceTransformers embedding model (default: %(default)s).",
    )
    parser.add_argument(
        "--max-chars",
        type=_positive_int,
        default=settings.chunk_max_chars,
        help="Maximum characters per chunk (default: %(default)s).",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=settings.chunk_overlap_chars,
        help="Character overlap between chunks (default: %(default)s).",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=64,
        help="Embedding batch size (default: %(default)s).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for rebuilding local ChromaDB and BM25 indexes."""
    settings = Settings()
    parser = build_parser(settings)
    args = parser.parse_args(argv)

    summary = rebuild_indexes(
        db_path=args.db_path,
        chroma_path=args.chroma_path,
        bm25_index_path=args.bm25_path,
        collection_name=args.collection,
        embedding_model=args.model,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
        batch_size=args.batch_size,
    )
    print(
        f"Indexed {summary.issues_read} issues into {summary.chunks_created} chunks "
        f"in {summary.duration_seconds:.2f}s -> "
        f"chroma={summary.chroma_path}, bm25={summary.bm25_index_path}"
    )


if __name__ == "__main__":
    main()
