import re
import time
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


def simple_tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


class HybridRetriever:
    def __init__(
        self,
        chunks: list[dict],
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        rrf_k: int = 60,
        embedder: SentenceTransformer | None = None,
    ):
        self.chunks = chunks
        self.chunk_map = {c["chunk_id"]: c for c in chunks}
        self.model_name = model_name
        self.rrf_k = rrf_k
        self.embedder = embedder or SentenceTransformer(model_name)

        # 1. Xây dựng FAISS Index (Cosine Similarity qua Inner Product trên vector chuẩn hóa)
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.encode(texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
        self.dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(self.dim)
        self.faiss_index.add(embeddings.astype("float32"))

        # 2. Xây dựng BM25 Index trên cùng tập chunk và thứ tự chunk_id
        tokenized_corpus = [simple_tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _semantic_candidates(
        self,
        query: str,
        limit: int,
        valid_ids: set[int] | None,
    ) -> list[tuple[int, float]]:
        q_emb = self.embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        search_limit = len(self.chunks) if valid_ids is not None else min(limit, len(self.chunks))
        scores, indices = self.faiss_index.search(q_emb.astype("float32"), search_limit)

        ranked = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                continue
            cid = self.chunks[idx]["chunk_id"]
            if valid_ids is None or cid in valid_ids:
                ranked.append((cid, float(score)))
            if len(ranked) >= limit:
                break
        return ranked

    def _keyword_candidates(
        self,
        query: str,
        limit: int,
        valid_ids: set[int] | None,
    ) -> list[tuple[int, float]]:
        q_tokens = simple_tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tokens)
        sorted_bm25_idx = np.argsort(bm25_scores)[::-1]

        ranked = []
        for idx in sorted_bm25_idx:
            score = float(bm25_scores[idx])
            if score <= 0.0:
                break
            cid = self.chunks[idx]["chunk_id"]
            if valid_ids is None or cid in valid_ids:
                ranked.append((cid, score))
            if len(ranked) >= limit:
                break
        return ranked

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_n: int = 8,
        selected_sources: list[str] | None = None,
        mode: str = "hybrid",
    ) -> tuple[list[dict], float]:
        """Truy vấn theo 3 chế độ: 'hybrid' (BM25 + FAISS + RRF), 'semantic' (FAISS), hoặc 'keyword' (BM25)."""
        if mode not in ("hybrid", "semantic", "keyword"):
            raise ValueError("mode phải là 'hybrid', 'semantic' hoặc 'keyword'")

        t0 = time.perf_counter()

        valid_ids = None
        if selected_sources:
            valid_ids = {c["chunk_id"] for c in self.chunks if c["source"] in selected_sources}
            if not valid_ids:
                return [], (time.perf_counter() - t0) * 1000

        if mode == "semantic":
            sem_cands = self._semantic_candidates(query, top_k, valid_ids)
            results = []
            for cid, score in sem_cands:
                item = dict(self.chunk_map[cid])
                item["retrieval_score"] = round(score, 5)
                item["rrf_score"] = round(score, 5)
                results.append(item)
            return results, (time.perf_counter() - t0) * 1000

        if mode == "keyword":
            kw_cands = self._keyword_candidates(query, top_k, valid_ids)
            results = []
            for cid, score in kw_cands:
                item = dict(self.chunk_map[cid])
                item["retrieval_score"] = round(score, 5)
                item["rrf_score"] = round(score, 5)
                results.append(item)
            return results, (time.perf_counter() - t0) * 1000

        # --- Hybrid Search: BM25 + FAISS + Reciprocal Rank Fusion (RRF) ---
        faiss_ranked = self._semantic_candidates(query, candidate_n, valid_ids)
        bm25_ranked = self._keyword_candidates(query, candidate_n, valid_ids)

        rrf_scores = {}
        for rank, (cid, _) in enumerate(faiss_ranked, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, (cid, _) in enumerate(bm25_ranked, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        fused_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
        results = []
        for cid in fused_ids:
            item = dict(self.chunk_map[cid])
            item["retrieval_score"] = round(rrf_scores[cid], 5)
            item["rrf_score"] = round(rrf_scores[cid], 5)
            results.append(item)

        latency_ms = (time.perf_counter() - t0) * 1000
        return results, latency_ms

    def compare_search_modes(
        self,
        query: str,
        top_k: int = 3,
        candidate_n: int = 8,
        selected_sources: list[str] | None = None,
    ) -> dict[str, tuple[list[dict], float]]:
        """So sánh trực tiếp 3 phương pháp: Keyword (BM25), Semantic (FAISS) và Hybrid (RRF) trên cùng query."""
        return {
            "keyword": self.search(query, top_k=top_k, candidate_n=candidate_n, selected_sources=selected_sources, mode="keyword"),
            "semantic": self.search(query, top_k=top_k, candidate_n=candidate_n, selected_sources=selected_sources, mode="semantic"),
            "hybrid": self.search(query, top_k=top_k, candidate_n=candidate_n, selected_sources=selected_sources, mode="hybrid"),
        }
