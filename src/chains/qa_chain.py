from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

from config.settings import settings


PROMPT_TEMPLATE = """
You are a helpful assistant.
Answer ONLY from the provided transcript context.
If the context is insufficient, just say you don't know.

Context:
{context}

Question: {question}
"""


class AskVidChain:
    def __init__(self, retriever) -> None:
        self.retriever = retriever
        self.llm = ChatGoogleGenerativeAI(model=settings.google_chat_model)
        self.prompt = PromptTemplate(
            template=PROMPT_TEMPLATE,
            input_variables=["context", "question"],
        )

    def answer(self, question: str) -> str:
        documents = self.retriever.invoke(question)
        context = "\n\n".join(document.page_content for document in documents)
        final_prompt = self.prompt.invoke({"context": context, "question": question})
        response = self.llm.invoke(final_prompt)

        if isinstance(response.content, list):
            return "\n".join(
                part.get("text", "")
                for part in response.content
                if isinstance(part, dict)
            )
        return str(response.content)
