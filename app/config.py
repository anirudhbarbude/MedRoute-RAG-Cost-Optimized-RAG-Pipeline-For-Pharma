import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    SMALL_MODEL: str = os.getenv("SMALL_MODEL", "llama-3.1-8b-instant")
    LARGE_MODEL: str = os.getenv("LARGE_MODEL", "llama-3.3-70b-versatile")
    REDIS_URL: str = os.getenv("REDIS_URL", "")
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.90"))

    SMALL_MODEL_COST_PER_1M: float = 0.15
    LARGE_MODEL_COST_PER_1M: float = 5.00

settings = Settings()
