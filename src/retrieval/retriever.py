from langchain_core.vectorstores import VectorStoreRetriever
from langchain_community.vectorstores import FAISS

from config.settings import settings


def create_retriever(vector_store: FAISS) -> VectorStoreRetriever:
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": settings.retrieval_k},
    )
