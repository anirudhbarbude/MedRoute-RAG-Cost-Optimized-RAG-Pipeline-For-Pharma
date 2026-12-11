import time
import streamlit as st
from app.cache import SemanticCache
from app.retriever import PharmaRetriever
from app.router import ModelRouter

st.set_page_config(
    page_title="MedRoute-RAG | Cost-Optimized Pharma AI",
    page_icon="💊",
    layout="wide",
)

@st.cache_resource
def load_pipeline():
    return SemanticCache(), PharmaRetriever(), ModelRouter()

cache, retriever, router = load_pipeline()

st.title("💊 MedRoute-RAG: Cost-Optimized Pharma AI Pipeline")
st.caption(
    "Enterprise Life-Sciences RAG combining **Redis Semantic Caching**, **FlashRank Reranking**, "
    "and **Complexity-Based LLM Routing** over FDA Drug Labels."
)

with st.sidebar:
    st.header("type .gitignoreClinical & Regulatory Query Consol")
    st.write("Click a sample clinical query or test a semantic paraphrase to see **$0.00** Redis cache hits:")

    presets = [
        "What is the starting dosage of Metformin?",
        "What is the usual initial dose for Metformin?",
        "What are the contraindications and boxed warnings for Metformin in renal impairment?",
        "Explain drug interactions between Atorvastatin and CYP3A4 inhibitors.",
        "When should Apixaban dose be reduced to 2.5 mg?",
    ]
    selected_preset = st.selectbox("Sample FDA Queries:", ["(Type your own below)"] + presets)

    st.divider()
    bypass_cache = st.checkbox("Bypass Semantic Cache", value=False)
    if st.button("Clear Redis Semantic Cache", use_container_width=True):
        cache.clear()
        st.success("Semantic cache cleared!")

default_q = "" if selected_preset == "(Type your own below)" else selected_preset
query = st.text_input("Ask a clinical or regulatory question about FDA drug labels:", value=default_q)

if st.button("Run Grounded Query", type="primary") and query.strip():
    start = time.perf_counter()

    cached = None if bypass_cache else cache.lookup(query)
    if cached:
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        result = {
            "answer": cached["answer"],
            "citations": cached["citations"],
            "cache_hit": True,
            "similarity": cached["similarity"],
            "route": "CACHE_FAST_PATH",
            "model_used": "Redis Semantic Cache",
            "tokens_used": 0,
            "estimated_cost_usd": 0.0,
            "latency_ms": latency_ms,
        }
    else:
        top_chunks = retriever.retrieve_and_rerank(query, initial_k=8, top_k=2)
        gen = router.generate_answer(query, top_chunks)
        cache.store(query, gen["answer"], gen["citations"])
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        result = {
            "answer": gen["answer"],
            "citations": gen["citations"],
            "cache_hit": False,
            "similarity": None,
            "route": gen["route"],
            "model_used": gen["model_used"],
            "tokens_used": gen["tokens_used"],
            "estimated_cost_usd": gen["estimated_cost_usd"],
            "latency_ms": latency_ms,
        }

    st.subheader("Pipeline Execution Telemetry")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cache Status", "HIT ⚡" if result["cache_hit"] else "MISS (Computed)")
    c2.metric("Routing Decision", result["route"])
    c3.metric("Estimated Cost", f"${result['estimated_cost_usd']:.6f}")
    c4.metric("End-to-End Latency", f"{result['latency_ms']} ms")

    st.subheader("GxP-Grounded Answer")
    st.info(result["answer"])

    st.markdown(f"**Model Used:** `{result['model_used']}` | **Tokens Used:** `{result['tokens_used']}`")
    if result["similarity"]:
        st.markdown(f"**Semantic Cache Cosine Similarity:** `{result['similarity']}`")
    st.markdown(f"**Verified FDA Label Citations:** `{', '.join(result['citations'])}`")
