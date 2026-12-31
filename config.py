import os
import time
from pathlib import Path
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")
DOCS_DIR = BASE_DIR / "sample_docs"
CHROMA_DIR = BASE_DIR / "chroma_db"

PROVIDER = os.getenv("RAG_PROVIDER", "gemini").lower()  # "gemini" or "groq"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 4
MAX_REWRITE_ATTEMPTS = 2
CALL_DELAY = 0.5


def get_llm(temperature: float = 0.0):
    if PROVIDER == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError("Missing GOOGLE_API_KEY environment variable.")
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=temperature, max_retries=3)

    if PROVIDER == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("Missing GROQ_API_KEY environment variable.")
        from langchain_groq import ChatGroq
        return ChatGroq(model=GROQ_MODEL, temperature=temperature, max_retries=3)

    raise ValueError(f"Unsupported provider '{PROVIDER}'. Choose 'gemini' or 'groq'.")


def invoke_with_retry(runnable, inputs: dict, retries: int = 3):
    for attempt in range(retries):
        try:
            time.sleep(CALL_DELAY)
            return runnable.invoke(inputs)
        except Exception as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"LLM invocation failed after {retries} retries: {exc}") from exc
            time.sleep(2 * (attempt + 1))
