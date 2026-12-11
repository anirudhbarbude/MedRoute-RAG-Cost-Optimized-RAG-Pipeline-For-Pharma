import json
import hashlib
import numpy as np
import redis
import fakeredis
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from app.config import settings

class SemanticCache:
    def __init__(self):
        if settings.REDIS_URL:
            self.client = redis.from_url(settings.REDIS_URL, decode_responses=True)
        else:
            self.client = fakeredis.FakeRedis(decode_responses=True)
        self.embed_fn = DefaultEmbeddingFunction()
        self.prefix = "semcache:"

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        va, vb = np.array(a), np.array(b)
        denom = np.linalg.norm(va) * np.linalg.norm(vb)
        return float(np.dot(va, vb) / denom) if denom != 0 else 0.0

    def lookup(self, query: str) -> dict | None:
        query_vec = self.embed_fn([query])[0].tolist()
        for key in self.client.scan_iter(f"{self.prefix}*"):
            raw = self.client.get(key)
            if not raw:
                continue
            entry = json.loads(raw)
            sim = self._cosine_similarity(query_vec, entry["embedding"])
            if sim >= settings.SIMILARITY_THRESHOLD:
                return {
                    "answer": entry["answer"],
                    "citations": entry["citations"],
                    "similarity": round(sim, 4),
                    "cached_query": entry["query"],
                }
        return None

    def store(self, query: str, answer: str, citations: list[str], ttl_seconds: int = 3600):
        query_vec = self.embed_fn([query])[0].tolist()
        key_hash = hashlib.sha256(query.encode()).hexdigest()[:16]
        payload = {
            "query": query,
            "embedding": query_vec,
            "answer": answer,
            "citations": citations,
        }
        self.client.setex(f"{self.prefix}{key_hash}", ttl_seconds, json.dumps(payload))

    def clear(self):
        for key in self.client.scan_iter(f"{self.prefix}*"):
            self.client.delete(key)
