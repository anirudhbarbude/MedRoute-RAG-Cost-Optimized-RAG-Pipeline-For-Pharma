import time
from fastapi import FastAPI
from pydantic import BaseModel
from app.cache import SemanticCache
from app.retriever import PharmaRetriever
from app.router import ModelRouter

app = FastAPI(
    title="MedRoute-RAG: Cost-Optimized Pharma RAG Microservice",
    description="Semantic caching (Redis) + FlashRank reranking + complexity-based LLM routing for FDA drug labels.",
    version="1.0.0",
)

cache = SemanticCache()
retriever = PharmaRetriever()
router = ModelRouter()

class QueryRequest(BaseModel):
    query: str
    bypass_cache: bool = False

@app.get("/health")
def health_check():
    return {"status": "healthy", "indexed_chunks": retriever.collection.count()}

@app.post("/query")
def query_pipeline(req: QueryRequest):
    start = time.perf_counter()

    if not req.bypass_cache:
        cached = cache.lookup(req.query)
        if cached:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return {
                "answer": cached["answer"],
                "citations": cached["citations"],
                "cache_hit": True,
                "cache_similarity": cached["similarity"],
                "route": "CACHE_FAST_PATH",
                "model_used": "none",
                "tokens_used": 0,
                "estimated_cost_usd": 0.0,
                "latency_ms": latency_ms,
            }

    top_chunks = retriever.retrieve_and_rerank(req.query, initial_k=8, top_k=2)
    result = router.generate_answer(req.query, top_chunks)
    cache.store(req.query, result["answer"], result["citations"])

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "cache_hit": False,
        "route": result["route"],
        "model_used": result["model_used"],
        "tokens_used": result["tokens_used"],
        "estimated_cost_usd": result["estimated_cost_usd"],
        "latency_ms": latency_ms,
    }
