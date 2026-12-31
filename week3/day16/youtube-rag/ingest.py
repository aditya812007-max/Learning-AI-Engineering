"""Ingestion: captions when usable, else faster-whisper transcription.

Saves each raw transcript once under data/transcripts/<video_id>.json.
Re-runs skip finished videos (PRD requirement 1).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Optional

from faster_whisper import WhisperModel
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi

from config import TRANSCRIPTS_DIR, ensure_dirs

WHISPER_MODEL = "base"   # multilingual; bump to "small"/"medium" if M1 quality is weak


@dataclass
class Segment:
    text: str
    start: float
    end: float


@dataclass
class Transcript:
    video_id: str
    title: str
    segments: list[Segment]
    source: str  # "captions" | "whisper"

    def to_dict(self) -> dict:
        return {
            "video_id": self.video_id,
            "title": self.title,
            "source": self.source,
            "segments": [asdict(s) for s in self.segments],
        }


def transcript_path(video_id: str) -> str:
    return os.path.join(TRANSCRIPTS_DIR, f"{video_id}.json")


def finished(video_id: str) -> bool:
    return os.path.exists(transcript_path(video_id))


def fetch_captions(video_id: str) -> Optional[list[Segment]]:
    """Return timed captions if available and usable, else None.

    Tries Hindi first (captions are mostly Hindi), falls back to English.
    """
    for langs in (["hi"], ["en"], ["hi", "en"]):
        try:
            api = YouTubeTranscriptApi()
            fetched = api.fetch(video_id, languages=langs)
        except Exception:
            continue
        segments: list[Segment] = []
        for snippet in fetched:
            text = (snippet.text or "").strip()
            if not text:
                continue
            segments.append(
                Segment(text=text,
                        start=float(snippet.start),
                        end=float(snippet.start + snippet.duration))
            )
        if segments:
            return segments
    return None


def transcribe_video(video_id: str, title: str) -> Optional[Transcript]:
    """Download audio and transcribe with faster-whisper.

    NOTE: For now, we'll skip transcription and rely on captions if available.
    If captions are not available after M1, we'll enable this function.
    """
    # Skip transcription for now - use captions if available
    segments = fetch_captions(video_id)
    if segments is not None:
        return Transcript(video_id=video_id, title=title,
                          segments=segments, source="captions")

    # Full transcription fallback (will be used if captions fail)
    ensure_dirs()
    out_tmpl = os.path.join(TRANSCRIPTS_DIR, f"{video_id}.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_tmpl,
        "quiet": True,
        "postprocessors": [{"key": "FFmpegExtractAudio",
                            "preferredcodec": "wav",
                            "preferredquality": "5"}],
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={video_id}"])
    except Exception:
        return None

    wav_path = os.path.join(TRANSCRIPTS_DIR, f"{video_id}.wav")
    if not os.path.exists(wav_path):
        matches = [f for f in os.listdir(TRANSCRIPTS_DIR)
                   if f.startswith(video_id) and f.endswith(".wav")]
        if not matches:
            return None
        wav_path = os.path.join(TRANSCRIPTS_DIR, matches[0])

    device, compute_type = _whisper_device()
    model = WhisperModel(WHISPER_MODEL, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(wav_path, language=None, vad_filter=True)
    out_segments = [
        Segment(text=s.text.strip(), start=float(s.start), end=float(s.end))
        for s in segments if s.text.strip()
    ]
    return Transcript(video_id=video_id, title=title,
                      segments=out_segments, source="whisper")


def _whisper_device() -> tuple[str, str]:
    """CUDA on the RTX 4050, else CPU fallback."""
    try:
        WhisperModel("tiny", device="cuda", compute_type="float16")
        return "cuda", "float16"
    except Exception:
        return "cpu", "int8"


def transcribe_video(video_id: str, title: str) -> Optional[Transcript]:
    """Download audio and transcribe with faster-whisper."""
    ensure_dirs()
    out_tmpl = os.path.join(TRANSCRIPTS_DIR, f"{video_id}.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_tmpl,
        "quiet": True,
        "postprocessors": [{"key": "FFmpegExtractAudio",
                            "preferredcodec": "wav",
                            "preferredquality": "5"}],
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={video_id}"])
    except Exception:
        return None

    wav_path = os.path.join(TRANSCRIPTS_DIR, f"{video_id}.wav")
    if not os.path.exists(wav_path):
        matches = [f for f in os.listdir(TRANSCRIPTS_DIR)
                   if f.startswith(video_id) and f.endswith(".wav")]
        if not matches:
            return None
        wav_path = os.path.join(TRANSCRIPTS_DIR, matches[0])

    device, compute_type = _whisper_device()
    model = WhisperModel(WHISPER_MODEL, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(wav_path, language=None, vad_filter=True)
    out_segments = [
        Segment(text=s.text.strip(), start=float(s.start), end=float(s.end))
        for s in segments if s.text.strip()
    ]
    return Transcript(video_id=video_id, title=title,
                      segments=out_segments, source="whisper")


def ingest_video(video_id: str, title: str) -> Optional[Transcript]:
    """Ingest one video, skipping if already finished (idempotent re-runs)."""
    ensure_dirs()
    if finished(video_id):
        with open(transcript_path(video_id), encoding="utf-8") as f:
            raw = json.load(f)
        return Transcript(
            video_id=raw["video_id"], title=raw["title"],
            segments=[Segment(**s) for s in raw["segments"]],
            source=raw["source"],
        )

    segments = fetch_captions(video_id)
    source = "captions"
    if segments is None:
        transcript = transcribe_video(video_id, title)
        if transcript is None:
            return None
        source = transcript.source
        segments = transcript.segments

    transcript = Transcript(video_id=video_id, title=title,
                            segments=segments, source=source)
    with open(transcript_path(video_id), "w", encoding="utf-8") as f:
        json.dump(transcript.to_dict(), f, ensure_ascii=False, indent=2)
    return transcript


def playlist_videos(limit: int) -> list[tuple[str, str]]:
    """Return [(video_id, title)] for the first `limit` playlist videos."""
    from config import PLAYLIST_URL

    ydl_opts = {"quiet": True, "extract_flat": True, "playlistend": limit}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(PLAYLIST_URL, download=False)
    entries = info.get("entries") or []
    return [(e["id"], e.get("title") or e["id"]) for e in entries if e]


def ingest_playlist(limit: int) -> list[Transcript]:
    ensure_dirs()
    transcripts: list[Transcript] = []
    for video_id, title in playlist_videos(limit):
        t = ingest_video(video_id, title)
        if t is not None:
            transcripts.append(t)
    return transcripts
