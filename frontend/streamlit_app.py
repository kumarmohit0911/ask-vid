import streamlit as st

from src.chains.qa_chain import AskVidChain
from src.ingestion.transcript_extractor import TranscriptExtractor
from src.ingestion.video_loader import extract_video_id
from src.processing.text_splitter import split_transcript
from src.retrieval.retriever import create_retriever
from src.utils.helpers import is_api_key_configured
from src.vectorstore.faiss_store import build_vector_store, load_vector_store
from src.evaluation.pipeline import evaluate_video


def main() -> None:
    st.set_page_config(page_title="AskVid", page_icon=":movie_camera:", layout="wide")
    st.title("AskVid")
    st.caption("Paste a YouTube link and ask questions about its transcript.")

    if not is_api_key_configured():
        st.error("Set GOOGLE_API_KEY in the .env file.")
        st.stop()

    video_url = st.text_input("YouTube URL or video ID")
    question = st.text_input("Ask a question")

    if st.button("Ask", type="primary") and video_url and question:
        try:
            video_id = extract_video_id(video_url)

            vector_store = load_vector_store(video_id)
            if vector_store is None:
                with st.spinner("Fetching transcript and building vector database..."):
                    transcript = TranscriptExtractor().get_transcript(video_id)
                    documents = split_transcript(transcript)
                    vector_store = build_vector_store(video_id, documents)

            retriever = create_retriever(vector_store)
            answer = AskVidChain(retriever).answer(question)
            st.markdown(answer)
        except Exception as exc:
            st.error(str(exc))

    if st.button("Run RAG evaluation") and video_url:
        try:
            video_id = extract_video_id(video_url)
            with st.spinner("Generating testset and evaluating the RAG pipeline..."):
                testset_df, results_df = evaluate_video(video_id)

            st.subheader("Generated testset")
            st.dataframe(testset_df, use_container_width=True)

            st.subheader("Evaluation results")
            st.dataframe(results_df, use_container_width=True)

            metric_columns = [
                column
                for column in results_df.columns
                if column in {"faithfulness", "context_recall"}
                or "factual_correctness" in column.lower()
            ]
            if metric_columns:
                st.subheader("Metric averages")
                st.dataframe(
                    results_df[metric_columns].mean(numeric_only=True).to_frame("average"),
                    use_container_width=True,
                )
        except Exception as exc:
            st.error(str(exc))
