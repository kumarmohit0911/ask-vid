# AskVid
Ask questions about the transcript of a YouTube video.

## Setup

1. Activate the existing Python virtual environment.
2. Copy `.env.example` to `.env`.
3. Set `GOOGLE_API_KEY` in `.env`.
4. Install requirements: `python -m pip install -r requirements.txt`
5. Run: `streamlit run app.py`

## Project Layout

The application is split into ingestion, processing, embeddings, vector storage,
retrieval, chain, configuration, and Streamlit frontend modules.
