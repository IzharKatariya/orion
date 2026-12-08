import asyncio
import uuid
from typing import List, Optional
from pinecone import Pinecone as PineconeClient
from app.config import get_settings
from app.cache.semantic_cache import SemanticCache
import structlog

logger = structlog.get_logger()
settings = get_settings()

class DocumentIndexer:

    UPSERT_BATCH = 96
    NAMESPACE = "orion"

    def __init__(self):
        self.index = None
        self._embed_model = None

    async def connect(self) -> None:
        try:
            self._embed_model = SemanticCache.get_model()
            pc = PineconeClient(api_key=settings.pinecone_api_key)
            self.index = pc.Index(settings.pinecone_index)
            stats = self.index.describe_index_stats()
            logger.info(
                "indexer_connected",
                index=settings.pinecone_index,
                vector_count=stats.total_vector_count,
            )
        except Exception as e:
            logger.warning("indexer_connect_failed", error=str(e))

    def _embed(self, text: str) -> List[float]:
        vector = self._embed_model.encode(text, normalize_embeddings=True)
        return vector.tolist()

    async def index_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[dict]] = None,
    ) -> int:
        if not documents:
            return 0
        if not self.index or not self._embed_model:
            logger.warning("index_skipped_no_connection")
            return 0

        metas = metadatas or [{} for _ in documents]

        vectors = []
        for doc, meta in zip(documents, metas):
            embedding = self._embed(doc)
            vectors.append({
                "id": str(uuid.uuid4()),
                "values": embedding,
                "metadata": {"text": doc, **meta},
            })

        total = 0
        loop = asyncio.get_event_loop()
        for i in range(0, len(vectors), self.UPSERT_BATCH):
            batch = vectors[i: i + self.UPSERT_BATCH]
            try:
                await loop.run_in_executor(
                    None,
                    lambda b=batch: self.index.upsert(
                        vectors=b,
                        namespace=self.NAMESPACE,
                    ),
                )
                total += len(batch)
                logger.info("batch_upserted", count=len(batch), total=total)
            except Exception as e:
                logger.error("upsert_failed", batch_start=i, error=str(e))
        return total
