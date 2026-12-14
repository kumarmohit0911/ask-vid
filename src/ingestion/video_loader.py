import re


YOUTUBE_ID_PATTERN = re.compile(
    r"(?:youtube\.com/(?:watch\?v=|embed/|shorts/)|youtu\.be/)([^&#/?]+)"
)


def extract_video_id(video_url: str) -> str:
    value = video_url.strip()
    match = YOUTUBE_ID_PATTERN.search(value)
    if match:
        return match.group(1)

    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value

    raise ValueError("Enter a valid YouTube URL or 11-character video ID.")
