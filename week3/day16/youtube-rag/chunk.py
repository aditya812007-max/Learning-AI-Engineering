"""Time-based chunking (PRD requirement 2).

75 s windows with 15 s overlap (60 s hop), first window at 75 s — the
baseline from prior art. Each chunk carries video_id, title, start, end.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from config import CHUNK_LEN_SEC, CHUNK_OVERLAP_SEC, CHUNK_START_SEC
from ingest import Segment, Transcript


@dataclass
class Chunk:
    video_id: str
    title: str
    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _segments_in_range(segments: list[Segment], start: float, end: float) -> list[str]:
    out: list[str] = []
    for seg in segments:
        if seg.end <= start:
            continue
        if seg.start >= end:
            break
        out.append(seg.text)
    return out


def chunk_transcript(transcript: Transcript) -> list[Chunk]:
    """Split a transcript into fixed time windows.

    Window i covers [start + i*hop, start + i*hop + len), hop = len - overlap.
    """
    if not transcript.segments:
        return []
    chunks: list[Chunk] = []
    hop = CHUNK_LEN_SEC - CHUNK_OVERLAP_SEC
    start = CHUNK_START_SEC
    last_end = transcript.segments[-1].end
    while start < last_end:
        end = start + CHUNK_LEN_SEC
        text = " ".join(_segments_in_range(transcript.segments, start, end)).strip()
        if text:
            chunks.append(Chunk(video_id=transcript.video_id, title=transcript.title,
                                start=start, end=end, text=text))
        start += hop
    return chunks
