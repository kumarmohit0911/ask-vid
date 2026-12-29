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

## RAG evaluation

Run evaluation for a YouTube video from the project root:

```bash
python -m scripts.run_evaluation "https://www.youtube.com/watch?v=VIDEO_ID"
```

Optional testset settings:

```bash
python -m scripts.run_evaluation "VIDEO_ID" --testset-size 5 --chunk-count 10
```

The pipeline generates a Ragas testset, retrieves contexts and generates RAG answers,
evaluates Faithfulness, Context Recall, and Factual Correctness, and writes CSV files
to `evaluation_results/`:

- `<video_id>_testset.csv`
- `<video_id>_evaluation.csv`
