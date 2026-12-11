from openai import OpenAI
from app.config import settings

class ModelRouter:
    def __init__(self):
        self.has_real_key = bool(settings.LLM_API_KEY and settings.LLM_API_KEY != "your_api_key_here")
        if self.has_real_key:
            self.client = OpenAI(api_key=settings.LLM_API_KEY, base_url=settings.LLM_BASE_URL)

    def classify_complexity(self, query: str) -> str:
        complex_keywords = ["interaction", "compare", "renal", "contraindicated", "pregnancy", "mechanism", "hepatic", "risk"]
        if not self.has_real_key:
            return "COMPLEX" if any(k in query.lower() for k in complex_keywords) else "SIMPLE"

        resp = self.client.chat.completions.create(
            model=settings.SMALL_MODEL,
            temperature=0,
            max_tokens=10,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Classify the medical query as SIMPLE (single factual lookup like dosage or indication) "
                        "or COMPLEX (multi-factor reasoning, drug interactions, contraindications, organ impairment). "
                        "Reply with ONLY one word: SIMPLE or COMPLEX."
                    ),
                },
                {"role": "user", "content": query},
            ],
        )
        label = resp.choices[0].message.content.strip().upper()
        return "COMPLEX" if "COMPLEX" in label else "SIMPLE"

    def generate_answer(self, query: str, chunks: list[dict], force_large: bool = False) -> dict:
        route = "COMPLEX" if force_large else self.classify_complexity(query)
        chosen_model = settings.LARGE_MODEL if route == "COMPLEX" else settings.SMALL_MODEL
        rate_per_1m = settings.LARGE_MODEL_COST_PER_1M if route == "COMPLEX" else settings.SMALL_MODEL_COST_PER_1M

        context_block = "\n\n".join([f"[{c['id']}] {c['text']}" for c in chunks])
        citations = [c["id"] for c in chunks]

        if not self.has_real_key:
            tokens_used = len(context_block.split()) + 40
            return {
                "answer": f"[Offline Mode] Grounded response based on {citations}: {chunks[0]['text'][:180]}...",
                "route": route,
                "model_used": chosen_model,
                "tokens_used": tokens_used,
                "estimated_cost_usd": round((tokens_used / 1_000_000) * rate_per_1m, 6),
                "citations": citations,
            }

        resp = self.client.chat.completions.create(
            model=chosen_model,
            temperature=0.1,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a GxP-compliant pharmaceutical AI assistant. Answer ONLY using the provided FDA label context. "
                        "Cite the exact source IDs in brackets like [id]. If the context lacks the answer, say 'Insufficient label evidence.'"
                    ),
                },
                {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {query}"},
            ],
        )
        tokens_used = resp.usage.total_tokens if resp.usage else 250
        cost_usd = (tokens_used / 1_000_000) * rate_per_1m

        return {
            "answer": resp.choices[0].message.content.strip(),
            "route": route,
            "model_used": chosen_model,
            "tokens_used": tokens_used,
            "estimated_cost_usd": round(cost_usd, 6),
            "citations": citations,
        }
