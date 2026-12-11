# MedRoute-RAG: Cost-Optimized Pharma RAG Microservice

A production-ready FastAPI + Streamlit RAG microservice tailored for regulated life-sciences documentation (FDA drug labels). Combines **Redis semantic caching**, **FlashRank cross-encoder reranking**, and **complexity-based LLM routing** to cut inference token spend while maintaining strict source citations.

## Architecture
1. **Layer 1 — Redis Semantic Cache:** Embeds incoming queries and checks cosine similarity (`>= 0.90`) against cached clinical queries for sub-50ms `$0.00` responses.
2. **Layer 2 — Vector Search + FlashRank Reranking:** Retrieves top-8 candidate passages from ChromaDB and compresses them via CPU cross-encoder reranking (`ms-marco-MiniLM-L-12-v2`) down to the top-2 highest-signal chunks.
3. **Layer 3 — Complexity Router:** Routes simple factual lookups to a fast low-cost model and escalates multi-factor clinical reasoning (interactions, renal/hepatic impairment, pregnancy contraindications) to a frontier reasoning model.

## Quickstart

    python -m venv venv
    source venv/bin/activate  # Windows: .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    pytest -v
    python benchmark.py
    streamlit run streamlit_app.py



<img width="1038" height="620" alt="Screenshot 2026-12-11 213617" src="https://github.com/user-attachments/assets/26d25fa1-ec5b-47c5-a44b-898d7a2b5634" />
