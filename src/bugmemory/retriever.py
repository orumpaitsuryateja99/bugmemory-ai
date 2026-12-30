"""Keyword (BM25), dense (ChromaDB), and hybrid RRF retrieval for BugMemory AI."""

from collections.abc import Sequence
from typing import Any

import chromadb

from bugmemory.config import Settings
from bugmemory.indexer import BM25Index, Embedder, SentenceTransformerEmbedder
from bugmemory.schemas import Chunk, RetrievalMode, RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    k: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Fuse ranked chunk lists using Reciprocal Rank Fusion (RRF).

    Score formula for each chunk `d`:
        RRF(d) = sum(1 / (k + rank_r(d))) across all lists where `d` appears,
    with 1-indexed ranks.
    """
    if k <= 0:
        raise ValueError("k must be a positive integer")
    if top_k <= 0:
        return []

    scores: dict[str, float] = {}
    chunks_by_id: dict[str, Chunk] = {}
    keyword_ranks: dict[str, int] = {}
    dense_ranks: dict[str, int] = {}
    dense_similarities: dict[str, float] = {}

    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            cid = item.chunk.chunk_id
            chunks_by_id.setdefault(cid, item.chunk)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

            if item.mode == "keyword":
                keyword_ranks.setdefault(cid, rank)
            elif item.mode == "dense":
                dense_ranks.setdefault(cid, rank)
                sim = item.dense_similarity if item.dense_similarity is not None else item.score
                dense_similarities.setdefault(cid, sim)
            else:
                if item.keyword_rank is not None:
                    keyword_ranks.setdefault(cid, item.keyword_rank)
                if item.dense_rank is not None:
                    dense_ranks.setdefault(cid, item.dense_rank)
                if item.dense_similarity is not None:
                    dense_similarities.setdefault(cid, item.dense_similarity)

    fused = [
        RetrievedChunk(
            chunk=chunks_by_id[cid],
            score=score,
            mode="hybrid",
            keyword_rank=keyword_ranks.get(cid),
            dense_rank=dense_ranks.get(cid),
            dense_similarity=dense_similarities.get(cid),
        )
        for cid, score in scores.items()
    ]
    fused.sort(key=lambda r: (-r.score, r.chunk.chunk_id))
    return fused[:top_k]


def _chunk_from_chroma(chunk_id: str, document: str, metadata: dict[str, Any]) -> Chunk:
    raw_comment_id = int(metadata.get("comment_id", -1))
    comment_id = raw_comment_id if raw_comment_id >= 0 else None
    source_type = metadata.get("source_type", "issue")
    return Chunk(
        chunk_id=chunk_id,
        issue_id=int(metadata["issue_id"]),
        issue_number=int(metadata["issue_number"]),
        source_type="comment" if source_type == "comment" else "issue",
        comment_id=comment_id,
        url=str(metadata["url"]),
        title=str(metadata.get("title", "")),
        text=document,
    )


class HybridRetriever:
    """Retrieves ranked issue/comment chunks via BM25, ChromaDB, or RRF hybrid mode."""

    def __init__(
        self,
        *,
        bm25_index: BM25Index | None = None,
        chroma_collection: Any = None,
        embedder: Embedder | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.bm25_index = bm25_index
        self.chroma_collection = chroma_collection
        self.embedder = embedder
        self.rrf_k = rrf_k

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
    ) -> "HybridRetriever":
        """Load persisted BM25 and ChromaDB indexes if present on disk."""
        bm25_index: BM25Index | None = None
        if settings.bm25_index_path.exists():
            bm25_index = BM25Index.load(settings.bm25_index_path)

        chroma_collection: Any = None
        if settings.chroma_path.exists():
            client = chromadb.PersistentClient(path=str(settings.chroma_path))
            existing = {col.name for col in client.list_collections()}
            if settings.chroma_collection in existing:
                chroma_collection = client.get_collection(name=settings.chroma_collection)

        active_embedder = embedder or SentenceTransformerEmbedder(
            model_name=settings.embedding_model
        )
        return cls(
            bm25_index=bm25_index,
            chroma_collection=chroma_collection,
            embedder=active_embedder,
            rrf_k=settings.rrf_k,
        )

    @property
    def bm25_ready(self) -> bool:
        """True if the BM25 index is loaded and contains at least one chunk."""
        return self.bm25_index is not None and len(self.bm25_index.chunks) > 0

    @property
    def chroma_ready(self) -> bool:
        """True if the ChromaDB collection is loaded and accessible."""
        return self.chroma_collection is not None

    def retrieve_keyword(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Rank chunks by BM25Okapi score, dropping zero-score non-matches."""
        if not self.bm25_index or top_k <= 0:
            return []
        scores = self.bm25_index.get_scores(query)
        scored = [
            (score, idx)
            for idx, score in enumerate(scores)
            if score > 0.0
        ]
        scored.sort(key=lambda pair: (-pair[0], self.bm25_index.chunks[pair[1]].chunk_id))

        return [
            RetrievedChunk(
                chunk=self.bm25_index.chunks[idx],
                score=float(score),
                mode="keyword",
                keyword_rank=rank,
            )
            for rank, (score, idx) in enumerate(scored[:top_k], start=1)
        ]

    def retrieve_dense(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Rank chunks by cosine similarity against the persisted ChromaDB collection."""
        if self.chroma_collection is None or self.embedder is None or top_k <= 0:
            return []
        query_vectors = self.embedder.embed([query])
        if not query_vectors:
            return []

        raw = self.chroma_collection.query(
            query_embeddings=query_vectors,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(ids, documents, metadatas, distances), start=1
        ):
            # ChromaDB cosine space returns distance in [0, 2]; convert to similarity.
            similarity = 1.0 - float(dist)
            chunk = _chunk_from_chroma(str(cid), str(doc), dict(meta or {}))
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=similarity,
                    mode="dense",
                    dense_rank=rank,
                    dense_similarity=similarity,
                )
            )
        return results

    def retrieve_hybrid(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Run BM25 and ChromaDB retrieval and fuse them with RRF."""
        if top_k <= 0:
            return []
        candidate_pool = max(top_k * 3, 20)
        keyword_hits = self.retrieve_keyword(query, top_k=candidate_pool)
        dense_hits = self.retrieve_dense(query, top_k=candidate_pool)
        return reciprocal_rank_fusion(
            [keyword_hits, dense_hits],
            k=self.rrf_k,
            top_k=top_k,
        )

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Dispatch retrieval for `keyword`, `dense`, or `hybrid` mode."""
        if mode == "keyword":
            return self.retrieve_keyword(query, top_k=top_k)
        if mode == "dense":
            return self.retrieve_dense(query, top_k=top_k)
        if mode == "hybrid":
            return self.retrieve_hybrid(query, top_k=top_k)
        raise ValueError(f"Unsupported retrieval mode: {mode}")
