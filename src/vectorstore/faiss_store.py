from pathlib import Path
from time import sleep

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from config.settings import settings
from src.embeddings.embedding_model import create_embeddings


def get_vector_store_path(video_id: str) -> Path:
    path = settings.vector_db_dir / video_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_vector_store(video_id: str) -> FAISS | None:
    path = get_vector_store_path(video_id)
    index_file = path / "index.faiss"
    if not index_file.exists():
        return None
    return FAISS.load_local(
        str(path),
        create_embeddings(),
        allow_dangerous_deserialization=True,
    )


def build_vector_store(video_id: str, documents: list[Document]) -> FAISS:
    embeddings = create_embeddings()
    path = get_vector_store_path(video_id)
    batch_size = 20
    vector_store: FAISS | None = None

    for index in range(0, len(documents), batch_size):
        batch = documents[index:index + batch_size]
        for attempt in range(5):
            try:
                if vector_store is None:
                    vector_store = FAISS.from_documents(batch, embeddings)
                else:
                    vector_store.add_documents(batch)
                break
            except Exception as exc:
                if "429" not in str(exc) and "RESOURCE_EXHAUSTED" not in str(exc):
                    raise
                if attempt == 4:
                    raise
                sleep(15 * (attempt + 1))

        sleep(1)

    if vector_store is None:
        raise ValueError("Cannot build a vector store without transcript chunks.")

    vector_store.save_local(str(path))
    return vector_store
