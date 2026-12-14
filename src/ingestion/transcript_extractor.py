from pathlib import Path

from youtube_transcript_api import YouTubeTranscriptApi

from config.settings import settings


class TranscriptExtractor:
    def __init__(self, transcript_dir: Path | None = None) -> None:
        self.transcript_dir = transcript_dir or settings.transcript_dir
        self.transcript_dir.mkdir(parents=True, exist_ok=True)

    def get_transcript(self, video_id: str) -> str:
        transcript_file = self.transcript_dir / f"{video_id}.txt"
        if transcript_file.exists():
            return transcript_file.read_text(encoding="utf-8")

        fetched = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
        transcript = " ".join(chunk.text for chunk in fetched)
        transcript_file.write_text(transcript, encoding="utf-8")
        return transcript
