"""
LiveKit Cloud WhatsApp Connector Bridge
---------------------------------------
Uses LiveKit Cloud's native WhatsApp Connector (handles Meta WebRTC, DTLS, ICE,
and codecs) and bridges audio directly into the existing FuelTracks AudioPipeline.
"""
import asyncio
import logging
from typing import Dict, Optional
import numpy as np

from config.settings import settings
from src.orchestrator.pipeline import AudioPipeline
from src.telephony.call_manager import CallManager, CallSession

logger = logging.getLogger(__name__)

_SAMPLE_RATE = 16000
_NUM_CHANNELS = 1
_FRAME_SAMPLES = 320  # 20ms at 16kHz


class LiveKitTurnManager:
    """TurnManager adapter that streams 16kHz mono PCM into a LiveKit AudioSource."""

    def __init__(self, audio_source):
        self.audio_source = audio_source
        self._playback_task: Optional[asyncio.Task] = None

    async def play_audio(
        self,
        session: CallSession,
        pcm_data: bytes,
        sample_rate: int = _SAMPLE_RATE,
        text: Optional[str] = None,
    ):
        from livekit import rtc

        if text:
            logger.info(f"[LiveKit] Playing: '{text}'")
        if self._playback_task and not self._playback_task.done():
            await self.stop_audio(session)

        session.is_playing = True
        session.barge_in_triggered = False

        async def _stream_pcm():
            samples = np.frombuffer(pcm_data, dtype=np.int16)
            if len(samples) == 0:
                return
            if sample_rate != _SAMPLE_RATE:
                target_len = int(len(samples) * _SAMPLE_RATE / sample_rate)
                if target_len <= 0:
                    return
                src_idx = np.arange(len(samples))
                dst_idx = np.linspace(0, len(samples) - 1, target_len)
                samples = np.interp(dst_idx, src_idx, samples).astype(np.int16)

            for start in range(0, len(samples), _FRAME_SAMPLES):
                chunk = samples[start : start + _FRAME_SAMPLES]
                if len(chunk) < _FRAME_SAMPLES:
                    padded = np.zeros(_FRAME_SAMPLES, dtype=np.int16)
                    padded[: len(chunk)] = chunk
                    chunk = padded
                frame = rtc.AudioFrame(
                    data=chunk.tobytes(),
                    sample_rate=_SAMPLE_RATE,
                    num_channels=_NUM_CHANNELS,
                    samples_per_channel=_FRAME_SAMPLES,
                )
                await self.audio_source.capture_frame(frame)

        self._playback_task = asyncio.create_task(_stream_pcm())
        try:
            await self._playback_task
        except asyncio.CancelledError:
            pass
        finally:
            session.is_playing = False
            self._playback_task = None

    async def stop_audio(self, session: CallSession):
        if self._playback_task and not self._playback_task.done():
            self._playback_task.cancel()
            try:
                await self._playback_task
            except asyncio.CancelledError:
                pass
        session.is_playing = False
        logger.info(f"[LiveKit] Stopped outbound audio for call {session.call_sid}")


_active_lk_calls: Dict[str, dict] = {}


def is_livekit_enabled() -> bool:
    return bool(
        settings.LIVEKIT_URL
        and settings.LIVEKIT_API_KEY
        and settings.LIVEKIT_API_SECRET
    )


async def cleanup_livekit_call(
    call_id: str,
    call_manager: CallManager,
    outcome: str = "completed",
):
    entry = _active_lk_calls.pop(call_id, None)
    if not entry:
        return
    logger.info(f"[LiveKit] Cleaning up WhatsApp call {call_id} ({outcome})")

    for key in ("reader_task", "hangup_task"):
        task = entry.get(key)
        if task and not task.done():
            task.cancel()

    pipeline: Optional[AudioPipeline] = entry.get("pipeline")
    if pipeline:
        pipeline.close()

    room = entry.get("room")
    if room:
        try:
            await room.disconnect()
        except Exception as exc:
            logger.warning(f"[LiveKit] Error disconnecting room for {call_id}: {exc}")

    lkapi = entry.get("lkapi")
    if lkapi:
        try:
            from livekit import api as lk_api
            await lkapi.connector.disconnect_whatsapp_call(
                lk_api.DisconnectWhatsAppCallRequest(whatsapp_call_id=call_id)
            )
        except Exception as exc:
            logger.debug(f"[LiveKit] disconnect_whatsapp_call error (ok if caller hung up): {exc}")
        try:
            await lkapi.aclose()
        except Exception:
            pass

    await call_manager.close_session(call_id, outcome=outcome)


async def handle_livekit_connect_event(
    phone_number_id: str,
    call_obj: dict,
    call_manager: CallManager,
):
    from livekit import api as lk_api
    from livekit import rtc

    call_id = call_obj.get("id", "")
    from_number = str(call_obj.get("from", "unknown"))
    to_number = str(call_obj.get("to", ""))
    session_info = call_obj.get("session") or {}
    sdp_offer = session_info.get("sdp", "")

    if not call_id or not sdp_offer:
        logger.warning("[LiveKit] Meta 'connect' event missing call_id or SDP offer.")
        return

    if call_id in _active_lk_calls:
        logger.info(f"[LiveKit] Duplicate connect event for {call_id}; ignoring.")
        return

    safe_room = f"wa-{abs(hash(call_id))}"
    logger.info(f"[LiveKit] Accepting WhatsApp call {call_id} into room {safe_room}")

    lkapi = lk_api.LiveKitAPI(
        url=settings.LIVEKIT_URL,
        api_key=settings.LIVEKIT_API_KEY,
        api_secret=settings.LIVEKIT_API_SECRET,
    )

    try:
        from livekit.protocol import rtc as proto_rtc
        sdp_obj = proto_rtc.SessionDescription(type="offer", sdp=sdp_offer)
        resp = await lkapi.connector.accept_whatsapp_call(
            lk_api.AcceptWhatsAppCallRequest(
                whatsapp_call_id=call_id,
                whatsapp_phone_number_id=phone_number_id,
                whatsapp_cloud_api_version=settings.WHATSAPP_API_VERSION.lstrip("v"),
                whatsapp_api_key=settings.WHATSAPP_TOKEN,
                sdp=sdp_obj,
                room_name=safe_room,
            )
        )
        room_name = getattr(resp, "room_name", None) or safe_room
        logger.info(f"[LiveKit] Accepted WhatsApp call {call_id} -> room '{room_name}'")
    except Exception as exc:
        logger.exception(f"[LiveKit] accept_whatsapp_call failed for {call_id}: {exc}")
        await lkapi.aclose()
        return

    token = (
        lk_api.AccessToken(settings.LIVEKIT_API_KEY, settings.LIVEKIT_API_SECRET)
        .with_identity(f"agent-{safe_room}")
        .with_grants(lk_api.VideoGrants(room_join=True, room=room_name))
        .to_jwt()
    )

    room = rtc.Room()
    audio_source = rtc.AudioSource(_SAMPLE_RATE, _NUM_CHANNELS)
    turn_manager = LiveKitTurnManager(audio_source)

    session = await call_manager.create_session(
        call_sid=call_id,
        from_number=from_number,
        to_number=to_number,
        call_type="support",
    )
    call_manager.link_stream(call_id, call_id)
    session.conversation_manager.language_profile.primary_language = settings.DEFAULT_LANGUAGE

    pipeline = AudioPipeline(session, turn_manager, sample_rate=_SAMPLE_RATE)

    state = {
        "room": room,
        "lkapi": lkapi,
        "pipeline": pipeline,
        "reader_task": None,
        "hangup_task": None,
    }
    _active_lk_calls[call_id] = state

    @room.on("track_subscribed")
    def on_track_subscribed(track, publication, participant):
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        logger.info(f"[LiveKit] Subscribed to caller audio from {participant.identity}")

        async def _read_caller_audio():
            audio_stream = rtc.AudioStream(track, sample_rate=_SAMPLE_RATE, num_channels=_NUM_CHANNELS)
            try:
                async for event in audio_stream:
                    pcm_bytes = bytes(event.frame.data)
                    if pcm_bytes:
                        await pipeline.process_inbound_audio(pcm_bytes)
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.info(f"[LiveKit] Caller audio stream ended for {call_id}: {exc}")

        state["reader_task"] = asyncio.create_task(_read_caller_audio())

    @room.on("participant_disconnected")
    def on_participant_disconnected(participant):
        logger.info(f"[LiveKit] Participant {participant.identity} disconnected from {room_name}")
        asyncio.create_task(cleanup_livekit_call(call_id, call_manager, outcome="completed"))

    async def _watch_hangup():
        try:
            while call_id in _active_lk_calls:
                if getattr(session, "should_hangup", False):
                    await cleanup_livekit_call(call_id, call_manager, outcome="completed")
                    break
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            pass

    state["hangup_task"] = asyncio.create_task(_watch_hangup())

    try:
        await room.connect(settings.LIVEKIT_URL, token)
        local_track = rtc.LocalAudioTrack.create_audio_track("agent-voice", audio_source)
        await room.local_participant.publish_track(local_track)
        logger.info(f"[LiveKit] Agent joined room '{room_name}' and published audio track.")
        asyncio.create_task(pipeline.trigger_initial_greeting())
    except Exception as exc:
        logger.exception(f"[LiveKit] Failed to join room '{room_name}': {exc}")
        await cleanup_livekit_call(call_id, call_manager, outcome="failed")
