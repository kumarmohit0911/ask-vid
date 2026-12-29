from __future__ import annotations

import asyncio
from pathlib import Path

import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from ragas import EvaluationDataset, aevaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextRecall,
    FactualCorrectness,
)
from ragas.testset import TestsetGenerator
from ragas.testset.transforms.default import default_transforms_for_prechunked

from config.settings import settings
from src.chains.qa_chain import AskVidChain
from src.ingestion.transcript_extractor import TranscriptExtractor
from src.processing.text_splitter import split_transcript
from src.retrieval.retriever import create_retriever
from src.vectorstore.faiss_store import build_vector_store, load_vector_store


METRIC_COLUMNS = [
    "faithfulness",
    "context_recall",
    "factual_correctness(mode=f1)",
]


def _to_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if hasattr(value, "content"):
        return _to_text(getattr(value, "content"))
    if isinstance(value, list):
        return "\n".join(
            _to_text(item)
            for item in value
            if item is not None
        ).strip()
    if isinstance(value, dict):
        text = value.get("text") or value.get("content")
        return str(text) if text is not None else ""
    return str(value)


def generate_testset(
    chunks,
    testset_size: int | None = None,
    chunk_count: int | None = None,
):
    embeddings = GoogleGenerativeAIEmbeddings(model=settings.google_embedding_model)
    llm = ChatGoogleGenerativeAI(
        model=settings.google_chat_model,
        temperature=0,
    )

    ragas_llm = LangchainLLMWrapper(llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)
    generator = TestsetGenerator(
        llm=ragas_llm,
        embedding_model=ragas_embeddings,
    )

    ragas_chunks = chunks[: chunk_count or settings.evaluation_chunk_count]
    transforms = default_transforms_for_prechunked(
        ragas_llm,
        ragas_embeddings,
    )

    return generator.generate_with_chunks(
        chunks=ragas_chunks,
        testset_size=testset_size or settings.testset_size,
        transforms=transforms,
    )


def build_evaluation_dataset(testset_df: pd.DataFrame, chain: AskVidChain) -> list[dict]:
    eval_data: list[dict] = []

    for sample in testset_df.to_dict(orient="records"):
        question = str(sample["user_input"])
        answer, contexts = chain.answer_with_context(question)

        eval_data.append(
            {
                "user_input": question,
                "retrieved_contexts": contexts,
                "response": _to_text(answer),
                "reference": _to_text(sample["reference"]),
            }
        )

    return eval_data


async def run_evaluation(eval_data: list[dict]):
    dataset = EvaluationDataset.from_list(eval_data)

    evaluator_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=settings.google_chat_model,
            temperature=0,
        )
    )

    results = await aevaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(),
            LLMContextRecall(),
            FactualCorrectness(),
        ],
        llm=evaluator_llm,
        raise_exceptions=True,
        batch_size=1,
    )
    return results


def evaluate_video(
    video_id: str,
    testset_size: int | None = None,
    chunk_count: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    vector_store = load_vector_store(video_id)
    if vector_store is None:
        transcript = TranscriptExtractor().get_transcript(video_id)
        documents = split_transcript(transcript)
        vector_store = build_vector_store(video_id, documents)
    else:
        transcript = TranscriptExtractor().get_transcript(video_id)
        documents = split_transcript(transcript)

    retriever = create_retriever(vector_store)
    chain = AskVidChain(retriever)

    testset = generate_testset(
        documents,
        testset_size=testset_size,
        chunk_count=chunk_count,
    )
    testset_df = testset.to_pandas()

    eval_data = build_evaluation_dataset(testset_df, chain)
    results = asyncio.run(run_evaluation(eval_data))
    results_df = results.to_pandas()

    settings.evaluation_results_dir.mkdir(parents=True, exist_ok=True)
    testset_df.to_csv(
        settings.evaluation_results_dir / f"{video_id}_testset.csv",
        index=False,
    )
    results_df.to_csv(
        settings.evaluation_results_dir / f"{video_id}_evaluation.csv",
        index=False,
    )

    return testset_df, results_df
