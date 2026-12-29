from pathlib import Path
from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: str
    google_chat_model: str = "gemini-3.5-flash-lite"
    google_embedding_model: str = "models/gemini-embedding-001"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retrieval_k: int = 4
    testset_size: int = 5
    evaluation_chunk_count: int = 10
    evaluation_results_dir: Path = PROJECT_ROOT / "evaluation_results"
    transcript_dir: Path = PROJECT_ROOT / "data" / "transcripts"
    vector_db_dir: Path = PROJECT_ROOT / "vector_db"


settings = Settings()
