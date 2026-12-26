"""
Groq Whisper Speech-to-Text (STT) Client
----------------------------------------
Transcribes PCM audio using Groq's free-tier whisper-large-v3-turbo model.
Matches the SarvamSTTClient.transcribe() return signature.
"""
import logging
from typing import Tuple
import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)
from config.settings import settings
from src.stt.sarvam_stt import pcm_to_wav

logger = logging.getLogger(__name__)

_RETRYABLE = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)

_LANG_NAME_TO_CODE = {
    "telugu": "te-IN",
    "te": "te-IN",
    "hindi": "hi-IN",
    "hi": "hi-IN",
    "tamil": "ta-IN",
    "ta": "ta-IN",
    "kannada": "kn-IN",
    "kn": "kn-IN",
    "malayalam": "ml-IN",
    "ml": "ml-IN",
    "marathi": "mr-IN",
    "mr": "mr-IN",
    "english": "en-IN",
    "en": "en-IN",
}


def _detect_script_language(text: str, fallback: str = "en-IN") -> str:
    if any("\u0c00" <= ch <= "\u0c7f" for ch in text):
        return "te-IN"
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return "hi-IN"
    if any("\u0b80" <= ch <= "\u0bff" for ch in text):
        return "ta-IN"
    return fallback


class GroqSTTClient:
    """Async STT client backed by Groq Whisper (whisper-large-v3-turbo)."""

    _client: httpx.AsyncClient | None = None

    def __init__(self):
        self.api_key = settings.GROQ_API_KEY
        self.api_url = "https://api.groq.com/openai/v1/audio/transcriptions"
        if GroqSTTClient._client is None:
            GroqSTTClient._client = httpx.AsyncClient(timeout=30.0)

    async def transcribe(
        self, pcm_data: bytes, sample_rate: int = 16000
    ) -> Tuple[str, str, float, float]:
        """
        Transcribe PCM audio using Groq Whisper.

        Returns:
            Tuple[transcript, detected_language, language_probability, duration_sec]
        """
        if not pcm_data or len(pcm_data) < 320:
            return "", settings.DEFAULT_LANGUAGE, 0.0, 0.0

        duration_sec = len(pcm_data) / (sample_rate * 2)
        if not self.api_key:
            logger.warning("Groq STT called without GROQ_API_KEY.")
            return "", settings.DEFAULT_LANGUAGE, 0.0, duration_sec

        wav_bytes = pcm_to_wav(pcm_data, sample_rate=sample_rate)
        try:
            return await self._transcribe_with_retry(wav_bytes, duration_sec)
        except Exception as exc:
            logger.error(f"Groq STT failed: {exc}")
            return "", settings.DEFAULT_LANGUAGE, 0.0, duration_sec

    @retry(
        retry=retry_if_exception_type(_RETRYABLE),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=6),
        stop=stop_after_attempt(3),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    async def _transcribe_with_retry(
        self, wav_bytes: bytes, duration_sec: float
    ) -> Tuple[str, str, float, float]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        files = {"file": ("speech.wav", wav_bytes, "audio/wav")}
        data = {
            "model": "whisper-large-v3-turbo",
            "response_format": "verbose_json",
        }
        response = await self._client.post(
            self.api_url, headers=headers, files=files, data=data
        )
        if response.status_code == 429:
            raise httpx.TimeoutException(
                f"Groq STT rate-limited (429): {response.text}",
                request=response.request,
            )
        if response.status_code != 200:
            logger.error(f"Groq STT error {response.status_code}: {response.text}")
            return "", settings.DEFAULT_LANGUAGE, 0.0, duration_sec

        payload = response.json()
        transcript = (payload.get("text") or "").strip()
        raw_lang = str(payload.get("language") or "").lower().strip()
        lang_code = _LANG_NAME_TO_CODE.get(
            raw_lang, _detect_script_language(transcript, settings.DEFAULT_LANGUAGE)
        )
        if lang_code not in ("te-IN", "ta-IN", "hi-IN"):
            lang_code = _detect_script_language(transcript, settings.DEFAULT_LANGUAGE)
        return transcript, lang_code, 0.9 if transcript else 0.0, duration_sec
