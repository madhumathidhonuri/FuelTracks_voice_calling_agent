"""
Meta WhatsApp WebRTC Turn Manager & Outbound Audio Track
--------------------------------------------------------
Streams 16kHz PCM agent speech over an aiortc WebRTC MediaStreamTrack (48kHz mono Opus)
with real-time barge-in cancellation.
"""
import asyncio
import fractions
import logging
import time
from collections import deque
from typing import Optional
import av
import numpy as np
from aiortc import MediaStreamTrack
from src.telephony.call_manager import CallSession

logger = logging.getLogger(__name__)

WEBRTC_SAMPLE_RATE = 48000
FRAME_DURATION_SEC = 0.020  # 20ms WebRTC Opus frame
SAMPLES_PER_FRAME = int(WEBRTC_SAMPLE_RATE * FRAME_DURATION_SEC)  # 960 samples


def _resample_to_48k_mono(pcm_data: bytes, source_rate: int) -> np.ndarray:
    """Convert 16-bit mono PCM at `source_rate` to 48kHz int16 numpy array."""
    samples = np.frombuffer(pcm_data, dtype=np.int16)
    if len(samples) == 0 or source_rate == WEBRTC_SAMPLE_RATE:
        return samples
    target_len = int(len(samples) * WEBRTC_SAMPLE_RATE / source_rate)
    if target_len <= 0:
        return np.array([], dtype=np.int16)
    src_idx = np.arange(len(samples))
    dst_idx = np.linspace(0, len(samples) - 1, target_len)
    return np.interp(dst_idx, src_idx, samples).astype(np.int16)


class AgentAudioTrack(MediaStreamTrack):
    """aiortc outbound audio track that streams queued agent PCM frames."""

    kind = "audio"

    def __init__(self):
        super().__init__()
        self._frames: deque[np.ndarray] = deque()
        self._pts = 0
        self._start_time: Optional[float] = None
        self._empty_event = asyncio.Event()
        self._empty_event.set()

    def enqueue_pcm(self, pcm_data: bytes, sample_rate: int = 16000) -> int:
        """Split PCM into 20ms 48kHz frames and queue for WebRTC playback."""
        samples_48k = _resample_to_48k_mono(pcm_data, sample_rate)
        if len(samples_48k) == 0:
            return 0
        self._empty_event.clear()
        count = 0
        for start in range(0, len(samples_48k), SAMPLES_PER_FRAME):
            chunk = samples_48k[start : start + SAMPLES_PER_FRAME]
            if len(chunk) < SAMPLES_PER_FRAME:
                padded = np.zeros(SAMPLES_PER_FRAME, dtype=np.int16)
                padded[: len(chunk)] = chunk
                chunk = padded
            self._frames.append(chunk)
            count += 1
        return count

    def clear(self):
        """Immediately drop all queued frames (used on customer barge-in)."""
        self._frames.clear()
        self._empty_event.set()

    async def wait_until_drained(self):
        await self._empty_event.wait()

    async def recv(self) -> av.AudioFrame:
        if self._start_time is None:
            self._start_time = time.monotonic()
        else:
            target = self._start_time + (self._pts / WEBRTC_SAMPLE_RATE)
            delay = target - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)

        if self._frames:
            samples = self._frames.popleft()
            if not self._frames:
                self._empty_event.set()
        else:
            samples = np.zeros(SAMPLES_PER_FRAME, dtype=np.int16)

        frame = av.AudioFrame.from_ndarray(
            samples.reshape(1, -1), format="s16", layout="mono"
        )
        frame.sample_rate = WEBRTC_SAMPLE_RATE
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, WEBRTC_SAMPLE_RATE)
        self._pts += SAMPLES_PER_FRAME
        return frame


class MetaWebRTCTurnManager:
    """TurnManager adapter for Meta WhatsApp WebRTC calls."""

    def __init__(self, audio_track: AgentAudioTrack):
        self.audio_track = audio_track
        self._playback_task: Optional[asyncio.Task] = None

    async def play_audio(
        self,
        session: CallSession,
        pcm_data: bytes,
        sample_rate: int = 16000,
        text: Optional[str] = None,
    ):
        if text:
            logger.info(f"[Meta WebRTC] Playing: '{text}'")
        if self._playback_task and not self._playback_task.done():
            await self.stop_audio(session)

        session.is_playing = True
        session.barge_in_triggered = False

        async def _wait_playback():
            queued = self.audio_track.enqueue_pcm(pcm_data, sample_rate)
            if queued > 0:
                await self.audio_track.wait_until_drained()

        self._playback_task = asyncio.create_task(_wait_playback())
        try:
            await self._playback_task
        except asyncio.CancelledError:
            self.audio_track.clear()
        finally:
            session.is_playing = False
            self._playback_task = None

    async def stop_audio(self, session: CallSession):
        self.audio_track.clear()
        if self._playback_task and not self._playback_task.done():
            self._playback_task.cancel()
            try:
                await self._playback_task
            except asyncio.CancelledError:
                pass
        session.is_playing = False
        logger.info(f"[Meta WebRTC] Cleared outbound audio for call {session.call_sid}")
