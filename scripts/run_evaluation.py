import argparse

from src.evaluation.pipeline import evaluate_video
from src.ingestion.video_loader import extract_video_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation for a YouTube video")
    parser.add_argument("video", help="YouTube URL or video ID")
    parser.add_argument("--testset-size", type=int, default=5)
    parser.add_argument("--chunk-count", type=int, default=10)
    args = parser.parse_args()

    video_id = extract_video_id(args.video)
    testset_df, results_df = evaluate_video(
        video_id,
        testset_size=args.testset_size,
        chunk_count=args.chunk_count,
    )

    print(f"Testset rows: {len(testset_df)}")
    print(results_df)


if __name__ == "__main__":
    main()
