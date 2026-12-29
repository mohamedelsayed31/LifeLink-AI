
"""LifeLink AAC - WebSocket to TCP Bridge.

Connects the React application to the Python TCP Server.
Academic demonstration only, not for real patient data.
"""

import asyncio
import json
import os
import re

from contextlib import suppress
from fastapi import FastAPI, WebSocket, WebSocketDisconnect


app = FastAPI(title="LifeLink AAC Socket Bridge")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8443",
        "http://127.0.0.1:8443",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


TCP_HOST = os.environ.get(
    "LIFELINK_TCP_HOST", "127.0.0.1"
)

TCP_PORT = int(
    os.environ.get("LIFELINK_TCP_PORT", "5050")
)


@app.get("/health")
def health():
    return {
        "bridge": "running",
        "tcp_target": f"{TCP_HOST}:{TCP_PORT}"
    }


@app.websocket("/ws/{role}/{room}")
async def websocket_bridge(
    ws: WebSocket,
    role: str,
    room: str
):
    await ws.accept()

    # Validate role and room.
    if role not in {"patient", "nurse"}:
        await ws.close(code=1008)
        return

    if role == "patient":
        if not room.isdigit() or len(room) > 8:
            await ws.close(code=1008)
            return

    # Read optional patient profile.
    user_id = ws.query_params.get(
        "user_id", ""
    )

    lang = ws.query_params.get(
        "lang", "en"
    )

    # Validate patient profile.
    if (
        not re.fullmatch(
            r"[A-Za-z0-9_-]{0,64}",
            user_id
        )
        or lang not in {"en", "ar"}
    ):
        await ws.close(code=1008)
        return

    # Connect WebSocket bridge to TCP Server.
    try:
        reader, writer = await asyncio.open_connection(
            TCP_HOST,
            TCP_PORT
        )

    except OSError:
        await ws.send_json({
            "type": "error",
            "message": "Socket server is offline"
        })

        await ws.close(code=1011)
        return

    # Demo role keys.
    if role == "patient":
        key = os.environ.get(
            "LIFELINK_PATIENT_KEY",
            "patient-demo"
        )

    else:
        key = os.environ.get(
            "LIFELINK_NURSE_KEY",
            "nurse-demo"
        )

    # Send patient profile to TCP Server.
    hello = {
        "type": "hello",
        "role": role,
        "room": room if role == "patient" else "",
        "key": key,
        "user_id": user_id if role == "patient" else "",
        "lang": lang if role == "patient" else "en"
    }

    writer.write(
        (
            json.dumps(
                hello,
                ensure_ascii=False
            ) + "\n"
        ).encode("utf-8")
    )

    await writer.drain()

    # TCP Server -> React Browser
    async def tcp_to_browser():
        while True:
            line = await reader.readline()

            if not line:
                break

            await ws.send_text(
                line.decode("utf-8").rstrip("\n")
            )

    # React Browser -> TCP Server
    async def browser_to_tcp():
        while True:
            obj = await ws.receive_json()

            if not isinstance(obj, dict):
                continue

            # Browser cannot overwrite the assigned role.
            if obj.get("type") == "hello":
                continue

            writer.write(
                (
                    json.dumps(
                        obj,
                        ensure_ascii=False
                    ) + "\n"
                ).encode("utf-8")
            )

            await writer.drain()

    tasks = [
        asyncio.create_task(
            tcp_to_browser()
        ),
        asyncio.create_task(
            browser_to_tcp()
        )
    ]

    try:
        done, pending = await asyncio.wait(
            tasks,
            return_when=asyncio.FIRST_COMPLETED
        )

        for task in pending:
            task.cancel()

        for task in done:
            with suppress(
                WebSocketDisconnect,
                asyncio.CancelledError,
                RuntimeError,
                OSError
            ):
                task.result()

    finally:
        for task in tasks:
            if not task.done():
                task.cancel()

        writer.close()

        with suppress(OSError):
            await writer.wait_closed()

        with suppress(RuntimeError, OSError):
            await ws.close()



# === LIFELINK CAMERA RUNTIME STEP 1 ===
# Single-PC university demo. Only local callers can control camera processes.
from fastapi import Request as VisionApiRequest
from fastapi import HTTPException as VisionApiException
from vision_runtime import VisionRuntime

vision_runtime = VisionRuntime()


def _only_local_camera_client(request: VisionApiRequest) -> None:
    if request.client is None or request.client.host not in ('127.0.0.1', '::1'):
        raise VisionApiException(status_code=403, detail='Local station only')
    if request.headers.get('origin') not in (None, 'http://127.0.0.1:8443', 'http://localhost:8443'):
        raise VisionApiException(status_code=403, detail='Invalid station origin')


@app.on_event('startup')
async def start_vision_runtime():
    if os.environ.get('LIFELINK_AUTO_VISION', '0') == '1':
        result = vision_runtime.start_welcome()
        print('[VISION STARTUP]', result, flush=True)


@app.on_event('shutdown')
async def stop_vision_runtime():
    vision_runtime.stop()


@app.get('/api/vision/status')
def get_vision_runtime_status():
    return vision_runtime.status()


@app.get('/api/vision/frame')
def get_camera_frame(request: VisionApiRequest):
    _only_local_camera_client(request)
    return {'jpeg': vision_runtime.frame, 'state': vision_runtime.telemetry.get('engine_state'), 'using': vision_runtime.telemetry.get('using')}


@app.post('/api/vision/start')
def start_automatic_camera(request: VisionApiRequest, data: dict):
    _only_local_camera_client(request)
    try:
        result = vision_runtime.start(data.get('role'), data.get('room', '204'), data.get('profile_id'), data.get('mode', 'auto'))
    except ValueError as exc:
        raise VisionApiException(status_code=400, detail=str(exc)) from exc
    if not result['process_running']:
        raise VisionApiException(status_code=503, detail=result.get('error') or 'Camera did not start')
    return result


@app.post('/api/vision/select')
def run_vision_mode_selection(request: VisionApiRequest):
    _only_local_camera_client(request)
    return vision_runtime.start_selection()


@app.post('/api/vision/welcome')
def return_to_welcome_camera(request: VisionApiRequest):
    _only_local_camera_client(request)
    return vision_runtime.start_welcome()


@app.post('/api/vision/stop')
def stop_camera_runtime(request: VisionApiRequest):
    _only_local_camera_client(request)
    return vision_runtime.stop()


# === LIFELINK NURSE CAMERA STEP 1 ===
@app.post('/api/vision/nurse/hand')
def activate_nurse_hand_camera(request: VisionApiRequest):
    _only_local_camera_client(request)
    try:
        result = vision_runtime.start_nurse_hand()
    except FileNotFoundError as exc:
        raise VisionApiException(status_code=503, detail=str(exc)) from exc
    if not result.get('process_running'):
        raise VisionApiException(
            status_code=503,
            detail=result.get('error') or 'Nurse camera did not start'
        )
    return result

# === LIFELINK NURSE OBJECT CAMERA STEP 1 ===
@app.post('/api/vision/nurse/object')
def activate_nurse_object_camera(request: VisionApiRequest):
    _only_local_camera_client(request)
    try:
        result = vision_runtime.start_nurse_object()
    except FileNotFoundError as exc:
        raise VisionApiException(status_code=503, detail=str(exc)) from exc
    if not result.get('process_running'):
        raise VisionApiException(
            status_code=503,
            detail=result.get('error') or 'Nurse object camera did not start'
        )
    return result


# Local profile directory (manual identity provider for the academic demo).
from profile_api import router as profile_router
app.include_router(profile_router)

# Face identification provider (Mazen): selects a profile by face, falls back to manual.
from face_api import build_face_router
app.include_router(build_face_router(vision_runtime))

from patient_controls import router as controls_router, bind_runtime
bind_runtime(vision_runtime)
app.include_router(controls_router)

# Registered phone nearby, by its Bluetooth MAC address
from bluetooth_api import router as bluetooth_router
app.include_router(bluetooth_router)


# === EMOTION AND GAZE (Malak, Basant) ===
# Sends the newest numbers to the patient page. No pictures, and nothing is saved.
@app.websocket('/ws/face')
async def face_stream(ws: WebSocket):
    client = ws.client.host if ws.client else None
    if client not in ('127.0.0.1', '::1') or ws.headers.get('origin') not in (None, 'http://localhost:8443', 'http://127.0.0.1:8443'):
        await ws.close(code=1008)
        return
    await ws.accept()
    last = None
    try:
        while True:
            now = (vision_runtime.face_seq, vision_runtime.face is None)
            if now != last:
                last = now
                await ws.send_json(vision_runtime.face or {'face': False, 'camera': False})
            await asyncio.sleep(0.03)
    except (WebSocketDisconnect, RuntimeError, OSError):
        pass
