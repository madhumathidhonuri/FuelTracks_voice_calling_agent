"""
Free Microsoft Edge Neural Text-to-Speech (TTS) Client
-----------------------------------------------------
Converts agent text to 16kHz 16-bit mono PCM audio using `edge-tts` and PyAV (`av`)
with zero API keys or billing required. Supports Telugu, Hindi, Tamil, and Indian English.
"""
import io
import logging
from typing import Tuple
import numpy as np

logger = logging.getLogger(__name__)

_VOICE_MAP = {
    "te-IN": "te-IN-ShrutiNeural",
    "hi-IN": "hi-IN-SwaraNeural",
    "ta-IN": "ta-IN-PallaviNeural",
    "kn-IN": "kn-IN-SapnaNeural",
    "ml-IN": "ml-IN-SobhanaNeural",
    "en-IN": "en-IN-NeerjaNeural",
}

_MOCK_SILENT_AUDIO = b"\x00" * 16000


def _pick_voice(text: str, language_code: str) -> str:
    if any("\u0c00" <= ch <= "\u0c7f" for ch in text):
        return _VOICE_MAP["te-IN"]
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return _VOICE_MAP["hi-IN"]
    if any("\u0b80" <= ch <= "\u0bff" for ch in text):
        return _VOICE_MAP["ta-IN"]
    return _VOICE_MAP.get(language_code, _VOICE_MAP["en-IN"])


def _decode_mp3_to_pcm16(mp3_bytes: bytes, target_rate: int = 16000) -> Tuple[bytes, int]:
    """Decode MP3 bytes to 16-bit mono PCM at `target_rate` using PyAV."""
    import av

    container = av.open(io.BytesIO(mp3_bytes), format="mp3")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=target_rate)
    chunks = []
    for frame in container.decode(audio=0):
        for resampled in resampler.resample(frame):
            arr = resampled.to_ndarray()
            chunks.append(arr.astype(np.int16).tobytes())
    # Flush resampler
    for resampled in resampler.resample(None):
        arr = resampled.to_ndarray()
        chunks.append(arr.astype(np.int16).tobytes())
    container.close()
    return b"".join(chunks), target_rate


class EdgeTTSClient:
    """Async TTS client backed by free Microsoft Edge Neural voices."""

    async def text_to_speech(
        self,
        text: str,
        language_code: str = "te-IN",
        speaker: str = "",
    ) -> Tuple[bytes, int, int]:
        """
        Convert text to 16kHz 16-bit mono PCM audio.

        Returns:
            Tuple[pcm_audio_bytes, sample_rate, num_characters]
        """
        num_chars = len(text or "")
        if not text or not text.strip():
            return b"", 16000, 0

        try:
            import edge_tts

            voice = _pick_voice(text, language_code)
            communicate = edge_tts.Communicate(text.strip(), voice)
            mp3_buffer = bytearray()
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    mp3_buffer.extend(chunk["data"])

            if not mp3_buffer:
                logger.warning("EdgeTTS returned empty audio stream.")
                return _MOCK_SILENT_AUDIO, 16000, num_chars

            pcm_bytes, rate = _decode_mp3_to_pcm16(bytes(mp3_buffer), target_rate=16000)
            return pcm_bytes, rate, num_chars
        except Exception as exc:
            logger.exception(f"EdgeTTS synthesis failed: {exc}")
            return _MOCK_SILENT_AUDIO, 16000, num_chars
