"""
Core configuration settings loaded from environment variables.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # OpenAI
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    # Any OpenAI-compatible endpoint, e.g. Groq: https://api.groq.com/openai/v1
    # Leave empty to talk to OpenAI directly.
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "")

    # Retrieval embeddings. "openai" uses OpenAIEmbeddings; "local" runs a
    # sentence-transformers model on this machine. Groq has no embeddings
    # endpoint, so a Groq deployment uses "local".
    EMBEDDING_BACKEND: str = os.getenv("EMBEDDING_BACKEND", "openai")
    LOCAL_EMBEDDING_MODEL: str = os.getenv(
        "LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # Database
    # PostgreSQL in production; SQLite by default so a fresh clone runs without
    # a database server. Override with DATABASE_URL.
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./data/depi_mentor.db")

    # ChromaDB
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")

    # RAG
    RAG_CHUNK_SIZE: int = int(os.getenv("RAG_CHUNK_SIZE", "800"))
    RAG_CHUNK_OVERLAP: int = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))
    RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "5"))

    # API
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))


settings = Settings()
