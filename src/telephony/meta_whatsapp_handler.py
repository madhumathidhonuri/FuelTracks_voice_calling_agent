"""
Meta WhatsApp Business Calling API (WebRTC) Handler
---------------------------------------------------
Handles incoming Meta `calls` webhooks (`connect` / `terminate`), negotiates
WebRTC SDP offer/answer via aiortc, and bridges caller audio into AudioPipeline.
"""
import asyncio
import logging
from typing import Dict, Optional
import av
import httpx
import numpy as np
from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from config.settings import settings
from src.orchestrator.pipeline import AudioPipeline
from src.telephony.call_manager import CallManager
from src.telephony.meta_turn_manager import AgentAudioTrack, MetaWebRTCTurnManager

logger = logging.getLogger(__name__)
logging.getLogger("aiortc.rtcdtlstransport").setLevel(logging.DEBUG)
logging.getLogger("aiortc.rtcpeerconnection").setLevel(logging.DEBUG)
router = APIRouter(tags=["Meta WhatsApp Calling"])

if settings.TURN_URL:
    try:
        from aioice import Connection as _AioiceConnection

        _orig_gather = _AioiceConnection.gather_candidates

        async def _relay_only_gather(self, *args, **kwargs):
            await _orig_gather(self, *args, **kwargs)
            relay = [c for c in self.local_candidates if getattr(c, "type", None) == "relay"]
            if relay:
                if hasattr(self, "_local_candidates") and isinstance(self._local_candidates, list):
                    self._local_candidates[:] = relay
                elif hasattr(self, "_protocols") and isinstance(self._protocols, list):
                    self._protocols[:] = [
                        p for p in self._protocols
                        if getattr(getattr(p, "candidate", None), "type", None) == "relay"
                    ]
                logger.info(f"aioice local_candidates restricted to {len(relay)} relay candidate(s)")

        _AioiceConnection.gather_candidates = _relay_only_gather
    except Exception as _exc:
        logger.warning(f"Could not install aioice relay-only filter: {_exc}")

meta_call_manager = CallManager()
_active_calls: Dict[str, dict] = {}


async def _post_meta_call_action(
    phone_number_id: str,
    call_id: str,
    action: str,
    sdp_answer: Optional[str] = None,
) -> bool:
    """Send pre_accept / accept / terminate action to Meta Graph API."""
    token = settings.WHATSAPP_TOKEN
    if not token:
        logger.error("WHATSAPP_TOKEN is missing; cannot send call action '%s'.", action)
        return False

    url = f"https://graph.facebook.com/{settings.WHATSAPP_API_VERSION}/{phone_number_id}/calls"
    payload: dict = {
        "messaging_product": "whatsapp",
        "call_id": call_id,
        "action": action,
    }
    if sdp_answer is not None:
        payload["session"] = {"sdp_type": "answer", "sdp": sdp_answer}

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(url, json=payload, headers=headers)
        if resp.status_code not in (200, 201):
            logger.error(
                f"Meta /calls action='{action}' failed ({resp.status_code}): {resp.text}"
            )
            return False
        logger.info(f"Meta /calls action='{action}' succeeded for call_id={call_id}")
        return True


async def _wait_for_ice_gathering(pc: RTCPeerConnection, timeout: float = 2.0):
    if pc.iceGatheringState == "complete":
        return
    done = asyncio.Event()

    @pc.on("icegatheringstatechange")
    def _on_ice_state():
        if pc.iceGatheringState == "complete":
            done.set()

    try:
        await asyncio.wait_for(done.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning("ICE gathering timed out; proceeding with gathered candidates.")


async def _cleanup_call(call_id: str, outcome: str = "completed"):
    entry = _active_calls.pop(call_id, None)
    if not entry:
        return
    logger.info(f"Cleaning up Meta WhatsApp call {call_id} ({outcome})")

    for task_key in ("reader_task", "hangup_watcher_task"):
        task = entry.get(task_key)
        if task and not task.done():
            task.cancel()

    pipeline: Optional[AudioPipeline] = entry.get("pipeline")
    if pipeline:
        pipeline.close()

    pc: Optional[RTCPeerConnection] = entry.get("pc")
    if pc:
        await pc.close()

    await meta_call_manager.close_session(call_id, outcome=outcome)


async def _handle_connect_event(
    phone_number_id: str,
    call_obj: dict,
):
    call_id = call_obj.get("id", "")
    from_number = str(call_obj.get("from", "unknown"))
    to_number = str(call_obj.get("to", ""))
    session_info = call_obj.get("session") or {}
    sdp_offer = session_info.get("sdp", "")

    if not call_id or not sdp_offer:
        logger.warning("Meta 'connect' event missing call_id or SDP offer.")
        return

    if call_id in _active_calls:
        logger.info(f"Duplicate connect event for call_id={call_id}; ignoring.")
        return

    ice_servers = [RTCIceServer(urls=["stun:stun.l.google.com:19302"])]
    if settings.TURN_URL:
        turn_urls = [u.strip() for u in settings.TURN_URL.split(",") if u.strip()]
        ice_servers.append(
            RTCIceServer(
                urls=turn_urls,
                username=settings.TURN_USERNAME or None,
                credential=settings.TURN_CREDENTIAL or None,
            )
        )
        logger.info(f"Configured TURN relay server(s) for call {call_id}: {turn_urls}")

    pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=ice_servers))
    agent_track = AgentAudioTrack()
    pc.addTrack(agent_track)

    turn_manager = MetaWebRTCTurnManager(agent_track)
    session = await meta_call_manager.create_session(
        call_sid=call_id,
        from_number=from_number,
        to_number=to_number,
        call_type="support",
    )
    meta_call_manager.link_stream(call_id, call_id)
    session.conversation_manager.language_profile.primary_language = settings.DEFAULT_LANGUAGE

    pipeline = AudioPipeline(session, turn_manager, sample_rate=16000)

    state = {
        "pc": pc,
        "pipeline": pipeline,
        "phone_number_id": phone_number_id,
        "reader_task": None,
        "hangup_watcher_task": None,
    }
    _active_calls[call_id] = state

    @pc.on("track")
    def on_track(track):
        if track.kind != "audio":
            return
        logger.info(f"Inbound WebRTC audio track received for call {call_id}")

        async def _read_inbound_audio():
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            try:
                while True:
                    frame = await track.recv()
                    for resampled in resampler.resample(frame):
                        pcm_bytes = resampled.to_ndarray().astype(np.int16).tobytes()
                        if pcm_bytes:
                            await pipeline.process_inbound_audio(pcm_bytes)
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.info(f"Inbound audio track ended for {call_id}: {exc}")

        state["reader_task"] = asyncio.create_task(_read_inbound_audio())

    @pc.on("connectionstatechange")
    async def on_connection_state_change():
        logger.info(f"WebRTC state for {call_id}: {pc.connectionState}")
        if pc.connectionState in ("failed", "closed", "disconnected"):
            await _cleanup_call(call_id, outcome="completed")

    async def _watch_hangup():
        try:
            while call_id in _active_calls:
                if getattr(session, "should_hangup", False):
                    await _post_meta_call_action(phone_number_id, call_id, "terminate")
                    await _cleanup_call(call_id, outcome="completed")
                    break
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            pass

    state["hangup_watcher_task"] = asyncio.create_task(_watch_hangup())

    try:
        logger.info(f"[SDP OFFER] call={call_id}\n{sdp_offer}")
        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp_offer, type="offer"))
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        await _wait_for_ice_gathering(pc, timeout=2.0)

        sdp_answer = pc.localDescription.sdp
        # Remove Docker bridge (172.17.0.1) candidates so Meta only sees the reachable EC2 IP
        sdp_lines = [
            line for line in sdp_answer.splitlines()
            if "172.17.0.1" not in line
        ]
        sdp_answer = "\r\n".join(sdp_lines) + "\r\n"
        if "a=setup:passive" in sdp_answer:
            sdp_answer = sdp_answer.replace("a=setup:passive", "a=setup:active")
            logger.info(f"Rewrote SDP answer DTLS role passive -> active for call {call_id}")
        if settings.PUBLIC_IP and settings.PRIVATE_IP:
            sdp_answer = sdp_answer.replace(settings.PRIVATE_IP, settings.PUBLIC_IP)
            logger.info(
                f"Rewrote SDP answer IP {settings.PRIVATE_IP} -> {settings.PUBLIC_IP} for call {call_id}"
            )
        if settings.TURN_URL:
            sdp_lines = sdp_answer.splitlines()
            relay_only = [
                line for line in sdp_lines
                if not line.startswith("a=candidate:") or " typ relay" in line
            ]
            if any(l.startswith("a=candidate:") for l in relay_only):
                sdp_answer = "\r\n".join(relay_only) + "\r\n"
                logger.info(f"Filtered SDP answer to relay-only candidates for call {call_id}")
        logger.info(f"[SDP ANSWER] call={call_id}\n{sdp_answer}")
        accepted = await _post_meta_call_action(phone_number_id, call_id, "accept", sdp_answer)
        if not accepted:
            await _cleanup_call(call_id, outcome="failed")
            return

        asyncio.create_task(pipeline.trigger_initial_greeting())
    except Exception as exc:
        logger.exception(f"Failed to negotiate WebRTC call {call_id}: {exc}")
        await _cleanup_call(call_id, outcome="failed")


@router.get("/meta/webhook")
async def verify_meta_webhook(
    hub_mode: str = Query(default="", alias="hub.mode"),
    hub_verify_token: str = Query(default="", alias="hub.verify_token"),
    hub_challenge: str = Query(default="", alias="hub.challenge"),
):
    if (
        hub_mode == "subscribe"
        and settings.WHATSAPP_VERIFY_TOKEN
        and hub_verify_token == settings.WHATSAPP_VERIFY_TOKEN
    ):
        return PlainTextResponse(hub_challenge)
    raise HTTPException(status_code=403, detail="Verification token mismatch")


@router.post("/meta/webhook")
async def receive_meta_call_webhook(request: Request):
    """Receives Meta WhatsApp `calls` webhook payloads (directly or forwarded)."""
    try:
        data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    if data.get("object") != "whatsapp_business_account":
        return JSONResponse({"status": "ignored"})

    for entry in data.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value") or {}
            calls = value.get("calls")
            if not calls:
                continue

            metadata = value.get("metadata") or {}
            phone_number_id = str(
                metadata.get("phone_number_id") or settings.WHATSAPP_PHONE_NUMBER_ID
            )

            for call_obj in calls:
                event = call_obj.get("event")
                call_id = call_obj.get("id", "")
                if event == "connect":
                    from src.telephony.livekit_whatsapp_bridge import (
                        handle_livekit_connect_event,
                        is_livekit_enabled,
                    )
                    if is_livekit_enabled():
                        asyncio.create_task(
                            handle_livekit_connect_event(phone_number_id, call_obj, meta_call_manager)
                        )
                    else:
                        asyncio.create_task(_handle_connect_event(phone_number_id, call_obj))
                elif event == "terminate" and call_id:
                    from src.telephony.livekit_whatsapp_bridge import (
                        cleanup_livekit_call,
                        is_livekit_enabled,
                    )
                    if is_livekit_enabled():
                        asyncio.create_task(
                            cleanup_livekit_call(call_id, meta_call_manager, outcome="completed")
                        )
                    else:
                        asyncio.create_task(_cleanup_call(call_id, outcome="completed"))

    return JSONResponse({"status": "ok"})
