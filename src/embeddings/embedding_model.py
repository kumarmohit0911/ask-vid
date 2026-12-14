from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config.settings import settings


def create_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=settings.google_embedding_model)
