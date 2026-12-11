from fastapi.testclient import TestClient
from app.main import app, cache

client = TestClient(app)

def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["indexed_chunks"] > 0

def test_semantic_cache_hit():
    cache.clear()
    r1 = client.post("/query", json={"query": "What is the standard starting dose of Metformin?"})
    assert r1.status_code == 200
    assert r1.json()["cache_hit"] is False

    r2 = client.post("/query", json={"query": "What is the usual starting dosage for Metformin?"})
    assert r2.status_code == 200
    assert r2.json()["cache_hit"] is True
    assert r2.json()["estimated_cost_usd"] == 0.0
