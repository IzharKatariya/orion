import asyncio
from typing import List, Optional
from rank_bm25 import BM25Okapi
from pinecone import Pinecone as PineconeClient
from app.config import get_settings
from app.cache.semantic_cache import SemanticCache
import structlog
import numpy as np

logger = structlog.get_logger()
settings = get_settings()

class HybridRetriever:

    RRF_K = 60
    NAMESPACE = "orion"

    def __init__(self):
        self.index = None
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_docs: List[str] = []
        self._embed_model = None

    async def connect(self) -> None:
        try:
            self._embed_model = SemanticCache.get_model()
            pc = PineconeClient(api_key=settings.pinecone_api_key)
            self.index = pc.Index(settings.pinecone_index)
            await self._build_bm25_index()
            logger.info(
                "pinecone_retriever_ready",
                index=settings.pinecone_index,
                bm25_docs=len(self._bm25_docs),
            )
        except Exception as e:
            logger.warning("pinecone_connect_failed", error=str(e))

    async def _build_bm25_index(self) -> None:
        if not self.index:
            return
        try:
            loop = asyncio.get_event_loop()
            docs = await loop.run_in_executor(None, self._fetch_all_texts)
            if docs:
                self._bm25_docs = docs
                tokenized = [d.lower().split() for d in docs]
                self._bm25 = BM25Okapi(tokenized)
                logger.info("bm25_index_built", doc_count=len(docs))
        except Exception as e:
            logger.warning("bm25_build_skipped", reason=str(e))

    def _fetch_all_texts(self) -> List[str]:
        texts = []
        try:
            zero_vector = [0.0] * 384
            results = self.index.query(
                namespace=self.NAMESPACE,
                vector=zero_vector,
                top_k=100,
                include_metadata=True,
            )
            for match in results.get("matches", []):
                text = match.get("metadata", {}).get("text", "")
                if text:
                    texts.append(text)
        except Exception as e:
            logger.warning("pinecone_fetch_texts_failed", error=str(e))
        return texts

    async def retrieve(self, query: str, top_k: int = 6) -> List[str]:
        loop = asyncio.get_event_loop()
        vec_docs = await loop.run_in_executor(
            None, self._vector_search, query, top_k * 2
        )
        bm25_docs = self._bm25_search(query, top_k * 2)
        fused = self._rrf_fuse(bm25_docs, vec_docs, top_k)
        logger.info(
            "retrieval_done",
            query=query[:50],
            vec_hits=len(vec_docs),
            bm25_hits=len(bm25_docs),
            fused=len(fused),
        )
        return fused

    def _embed(self, text: str) -> List[float]:
        vector = self._embed_model.encode(text, normalize_embeddings=True)
        return vector.tolist()

    def _vector_search(self, query: str, top_k: int) -> List[str]:
        if not self.index or not self._embed_model:
            return []
        try:
            vector = self._embed(query)
            results = self.index.query(
                namespace=self.NAMESPACE,
                vector=vector,
                top_k=top_k,
                include_metadata=True,
            )
            return [
                match.get("metadata", {}).get("text", "")
                for match in results.get("matches", [])
                if match.get("metadata", {}).get("text")
            ]
        except Exception as e:
            logger.warning("vector_search_failed", error=str(e))
            return []

    def _bm25_search(self, query: str, top_k: int) -> List[str]:
        if not self._bm25 or not self._bm25_docs:
            return []
        scores = self._bm25.get_scores(query.lower().split())
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self._bm25_docs[i] for i in top_indices if scores[i] > 0]

    def _rrf_fuse(
        self, list_a: List[str], list_b: List[str], top_k: int
    ) -> List[str]:
        scores: dict[str, float] = {}
        for rank, doc in enumerate(list_a):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (self.RRF_K + rank + 1)
        for rank, doc in enumerate(list_b):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (self.RRF_K + rank + 1)
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in sorted_docs[:top_k]]
