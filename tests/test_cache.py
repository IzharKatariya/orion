import pytest
import numpy as np
import json
from unittest.mock import AsyncMock, MagicMock, patch
from app.cache.semantic_cache import SemanticCache

@pytest.fixture
def cache():
    c = SemanticCache()
    c.redis = AsyncMock()
    c.redis.smembers = AsyncMock(return_value=set())
    c.redis.pipeline = MagicMock(return_value=AsyncMock())
    return c

@pytest.mark.asyncio
async def test_miss_on_empty(cache):
    result = await cache.get("what is RAG?")
    assert result is None

@pytest.mark.asyncio
async def test_hit_above_threshold(cache):
    prompt = "explain hybrid retrieval"
    value = {"output": "BM25 + vector + RRF", "confidence": 0.88}
    vec = np.ones(384) / np.sqrt(384)
    h = cache._hash(prompt)

    with patch.object(cache, "_embed", return_value=vec):
        cache.redis.smembers = AsyncMock(return_value={h})
        cache.redis.get = AsyncMock(
            side_effect=lambda key: (
                json.dumps(vec.tolist()) if "emb:" in key
                else json.dumps(value)
            )
        )
        result = await cache.get(prompt)

    assert result is not None
    assert result["output"] == value["output"]
