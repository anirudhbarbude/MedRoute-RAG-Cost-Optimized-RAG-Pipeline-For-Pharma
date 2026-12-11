import chromadb
from flashrank import Ranker, RerankRequest
from app.data_loader import load_fda_documents

class PharmaRetriever:
    def __init__(self):
        self.chroma = chromadb.Client()
        self.collection = self.chroma.get_or_create_collection(name="fda_drug_labels")
        self.ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
        self._ingest()

    def _ingest(self):
        if self.collection.count() > 0:
            return
        docs = load_fda_documents()
        self.collection.add(
            ids=[d["id"] for d in docs],
            documents=[d["text"] for d in docs],
            metadatas=[{"drug": d["drug"], "section": d["section"]} for d in docs],
        )

    def retrieve_and_rerank(self, query: str, initial_k: int = 8, top_k: int = 2) -> list[dict]:
        n_results = min(initial_k, self.collection.count())
        raw = self.collection.query(query_texts=[query], n_results=n_results)

        passages = []
        for idx, doc_text in enumerate(raw["documents"][0]):
            passages.append({
                "id": raw["ids"][0][idx],
                "text": doc_text,
                "meta": raw["metadatas"][0][idx],
            })

        rerank_req = RerankRequest(query=query, passages=passages)
        ranked = self.ranker.rerank(rerank_req)
        return ranked[:top_k]
