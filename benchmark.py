import time
from app.cache import SemanticCache
from app.retriever import PharmaRetriever
from app.router import ModelRouter

QUERIES = [
    "What is the starting dosage of Metformin?",
    "What is the usual initial dose for Metformin?",
    "What is the standard starting dose of Atorvastatin?",
    "What is the recommended starting dosage for Atorvastatin?",
    "When should Apixaban dose be reduced to 2.5 mg?",
    "What are the contraindications and boxed warnings for Metformin in renal impairment?",
    "What happens if Lisinopril is taken during pregnancy?",
    "Explain drug interactions between Atorvastatin and CYP3A4 inhibitors.",
    "What is the typical hypertension starting dose for Lisinopril?",
    "What is the initial hypertension dose of Lisinopril?",
]

def run_benchmark():
    retriever = PharmaRetriever()
    router = ModelRouter()
    cache = SemanticCache()
    cache.clear()

    naive_tokens, naive_cost = 0, 0.0
    t0 = time.perf_counter()
    for q in QUERIES:
        chunks = retriever.retrieve_and_rerank(q, initial_k=6, top_k=6)
        res = router.generate_answer(q, chunks, force_large=True)
        naive_tokens += res["tokens_used"]
        naive_cost += res["estimated_cost_usd"]
    naive_time = time.perf_counter() - t0

    opt_tokens, opt_cost, cache_hits = 0, 0.0, 0
    t1 = time.perf_counter()
    for q in QUERIES:
        hit = cache.lookup(q)
        if hit:
            cache_hits += 1
            continue
        chunks = retriever.retrieve_and_rerank(q, initial_k=6, top_k=2)
        res = router.generate_answer(q, chunks, force_large=False)
        cache.store(q, res["answer"], res["citations"])
        opt_tokens += res["tokens_used"]
        opt_cost += res["estimated_cost_usd"]
    opt_time = time.perf_counter() - t1

    token_drop = ((naive_tokens - opt_tokens) / naive_tokens) * 100
    cost_drop = ((naive_cost - opt_cost) / naive_cost) * 100

    print("\n=== MEDROUTE-RAG BENCHMARK RESULTS ===")
    print(f"Naive Baseline : {naive_tokens} tokens | ${naive_cost:.5f} | {naive_time:.2f}s")
    print(f"MedRoute-RAG   : {opt_tokens} tokens | ${opt_cost:.5f} | {opt_time:.2f}s (Cache Hits: {cache_hits}/{len(QUERIES)})")
    print(f"Token Reduction: {token_drop:.1f}% | Cost Reduction: {cost_drop:.1f}%\n")

if __name__ == "__main__":
    run_benchmark()
