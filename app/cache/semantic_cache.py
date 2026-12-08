import json
from datetime import datetime, date
import hashlib
import numpy as np
from typing import Optional, Any, Dict
import redis.asyncio as aioredis
from sentence_transformers import SentenceTransformer
from app.config import get_settings
import structlog

logger = structlog.get_logger()
settings = get_settings()

_shared_model: Optional[SentenceTransformer] = None

class SemanticCache:

    PREFIX_EMB = "orion:sem:emb:"
    PREFIX_VAL = "orion:sem:val:"
    INDEX_KEY = "orion:sem:idx"

    def __init__(self):
        self.redis: Optional[aioredis.Redis] = None
        self.model = SemanticCache.get_model()
        self.threshold = settings.semantic_cache_threshold
        self.ttl = settings.redis_semantic_cache_ttl

    async def connect(self):
        self.redis = await aioredis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
        )
        logger.info("semantic_cache_connected", threshold=self.threshold)

    async def disconnect(self):
        if self.redis:
            await self.redis.aclose()

    def _embed(self, text: str) -> np.ndarray:
        return self.model.encode(text, normalize_embeddings=True)

    def _cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    def _hash(self, text: str, namespace: str = "default") -> str:
        key_input = text if namespace == "default" else f"{namespace}::{text}"
        return hashlib.sha256(key_input.encode()).hexdigest()[:16]

    def _index_key(self, namespace: str = "default") -> str:
        return self.INDEX_KEY if namespace == "default" else f"{self.INDEX_KEY}:{namespace}"

    async def get(self, prompt: str, namespace: str = "default") -> Optional[Dict[str, Any]]:
        if not self.redis:
            return None

        idx_key = self._index_key(namespace)
        query_emb = self._embed(prompt)
        all_hashes = await self.redis.smembers(idx_key)

        if not all_hashes:
            return None

        best_sim = 0.0
        best_hash = None

        for h in all_hashes:
            emb_json = await self.redis.get(f"{self.PREFIX_EMB}{h}")
            if not emb_json:
                await self.redis.srem(idx_key, h)
                continue
            cached_emb = np.array(json.loads(emb_json))
            sim = self._cosine_sim(query_emb, cached_emb)
            if sim > best_sim:
                best_sim = sim
                best_hash = h

        if best_sim >= self.threshold and best_hash:
            val_json = await self.redis.get(f"{self.PREFIX_VAL}{best_hash}")
            if val_json:
                logger.info("cache_hit", namespace=namespace, similarity=round(best_sim, 4))
                return json.loads(val_json)

        return None

    async def set(self, prompt: str, value: Dict[str, Any], namespace: str = "default") -> None:
        if not self.redis:
            return

        idx_key = self._index_key(namespace)
        h = self._hash(prompt, namespace=namespace)
        emb = self._embed(prompt).tolist()

        pipe = self.redis.pipeline()
        def _default(obj):
            if isinstance(obj, (datetime, date)):
                return obj.isoformat()
            raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

        pipe.setex(f"{self.PREFIX_EMB}{h}", self.ttl, json.dumps(emb))
        pipe.setex(f"{self.PREFIX_VAL}{h}", self.ttl, json.dumps(value, default=_default))
        pipe.sadd(idx_key, h)
        pipe.expire(idx_key, self.ttl)
        await pipe.execute()

    async def flush(self) -> None:
        all_hashes = await self.redis.smembers(self.INDEX_KEY)
        for h in all_hashes:
            await self.redis.delete(
                f"{self.PREFIX_EMB}{h}", f"{self.PREFIX_VAL}{h}"
            )
        await self.redis.delete(self.INDEX_KEY)
        logger.warning("semantic_cache_flushed")

    @classmethod
    def get_model(cls) -> SentenceTransformer:
        global _shared_model
        if _shared_model is None:
            _shared_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
        return _shared_model
