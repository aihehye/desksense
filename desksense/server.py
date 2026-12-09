"""Starlette + WebSocket server for DeskSense live acoustic desk touchscreen."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from .actions import ACTION_LABELS, trigger_os_action
from .audio import TapDetectorStream, list_input_devices
from .model import (
    DeskSenseNet,
    load_checkpoint,
    predict_tap,
    save_checkpoint,
    spectrogram_preview,
    train_desksense,
)

UI_PATH = Path(__file__).parent / "ui.html"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CKPT_PATH = DATA_DIR / "desksense_model.pt"

DEFAULT_ZONES = [
    {"id": "left", "name": "Left Desk", "x": 16, "y": 54, "color": "#38bdf8", "drum": "kick", "action": "prev_track"},
    {"id": "front_left", "name": "Front Left", "x": 36, "y": 82, "color": "#a78bfa", "drum": "snare", "action": "play_pause"},
    {"id": "front_right", "name": "Front Right", "x": 64, "y": 82, "color": "#34d399", "drum": "hihat", "action": "vol_down"},
    {"id": "right", "name": "Right Desk", "x": 84, "y": 54, "color": "#fb923c", "drum": "clap", "action": "next_track"},
    {"id": "ignore", "name": "Ignore / Noise", "x": 50, "y": 14, "color": "#94a3b8", "drum": "none", "action": "none", "is_ignore": True},
]


class AppState:
    def __init__(self) -> None:
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.clients: set[WebSocket] = set()
        self.zones: list[dict[str, Any]] = [dict(z) for z in DEFAULT_ZONES]
        self.samples: dict[str, list[tuple[np.ndarray, int]]] = {z["id"]: [] for z in self.zones}

        # Modes: "idle" | "record" | "live"
        self.mode: str = "idle"
        self.record_zone_id: Optional[str] = None
        self.record_armed_at: float = 0.0  # 350ms grace delay so your mouse click isn't recorded
        self.live_output: str = "drums"  # "radar" | "drums" | "os_actions"
        self.confidence_threshold: float = 0.72

        self.model: Optional[DeskSenseNet] = None
        self.model_zone_ids: list[str] = []
        self.model_info: Optional[dict[str, Any]] = None
        self.training: bool = False

        self.audio: Optional[TapDetectorStream] = None
        self.audio_info: dict[str, Any] = {}
        self.audio_error: Optional[str] = None

        self._try_load_checkpoint()

    def _try_load_checkpoint(self) -> None:
        try:
            ckpt = load_checkpoint(CKPT_PATH)
            if ckpt is not None:
                self.model = ckpt["model"]
                self.model_zone_ids = list(ckpt["zone_ids"])
                if ckpt.get("zones_meta"):
                    self.zones = list(ckpt["zones_meta"])
                    if not any(z.get("id") == "ignore" for z in self.zones):
                        self.zones.append(dict(DEFAULT_ZONES[-1]))
                    self.samples = {z["id"]: [] for z in self.zones}
                self.model_info = {
                    "param_count": ckpt["param_count"],
                    "train_acc": round(float(ckpt["train_acc"]) * 100, 1),
                    "val_acc": round(float(ckpt["val_acc"]) * 100, 1),
                    "samples_used": int(ckpt["samples_used"]),
                    "zone_ids": self.model_zone_ids,
                }
        except Exception:
            pass

    def start_audio(self, device_index: Optional[int] = None) -> None:
        if self.audio is None:
            self.audio = TapDetectorStream(
                on_tap=self._on_tap,
                on_meter=self._on_meter,
                device_index=device_index,
            )
        try:
            self.audio_info = self.audio.start(device_index=device_index)
            self.audio_error = None
        except Exception as exc:
            self.audio_error = str(exc)

    def stop_audio(self) -> None:
        if self.audio is not None:
            self.audio.stop()

    def broadcast_threadsafe(self, payload: dict[str, Any]) -> None:
        if self.loop is None or not self.clients:
            return
        msg = json.dumps(payload)
        asyncio.run_coroutine_threadsafe(self._broadcast(msg), self.loop)

    async def _broadcast(self, msg: str) -> None:
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def snapshot(self) -> dict[str, Any]:
        return {
            "type": "state",
            "mode": self.mode,
            "record_zone_id": self.record_zone_id,
            "live_output": self.live_output,
            "confidence_threshold": self.confidence_threshold,
            "zones": [
                {**z, "count": len(self.samples.get(z["id"], []))}
                for z in self.zones
            ],
            "devices": [asdict(d) for d in list_input_devices()],
            "audio_info": self.audio_info,
            "audio_error": self.audio_error,
            "sensitivity": self.audio.sensitivity if self.audio else 7.0,
            "min_peak": self.audio.min_peak if self.audio else 0.010,
            "model_info": self.model_info,
            "training": self.training,
            "action_labels": ACTION_LABELS,
        }

    def _on_meter(self, rms: float, noise_floor: float, wave: list[float]) -> None:
        self.broadcast_threadsafe(
            {
                "type": "meter",
                "rms": round(rms, 5),
                "noise_floor": round(noise_floor, 5),
                "wave": [round(x, 4) for x in wave],
            }
        )

    def _on_tap(self, clip: np.ndarray, sr: int, peak: float) -> None:
        spec_img = spectrogram_preview(clip, sr)
        ts = time.time()

        if self.mode == "record" and self.record_zone_id:
            if time.monotonic() < self.record_armed_at:
                return  # Ignore the mouse click used to select the zone
            zid = self.record_zone_id
            if zid not in self.samples:
                self.samples[zid] = []
            self.samples[zid].append((clip, sr))
            self.broadcast_threadsafe(
                {
                    "type": "recorded_tap",
                    "zone_id": zid,
                    "count": len(self.samples[zid]),
                    "peak": round(peak, 4),
                    "spec": spec_img,
                    "ts": ts,
                }
            )
            return

        if self.mode == "live" and self.model is not None and self.model_zone_ids:
            t0 = time.perf_counter()
            pred = predict_tap(self.model, self.model_zone_ids, clip, sr)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            zone_meta = next((z for z in self.zones if z["id"] == pred["zone_id"]), None)
            is_ignore = bool(zone_meta and zone_meta.get("is_ignore"))
            accepted = (pred["confidence"] >= self.confidence_threshold) and (not is_ignore)

            triggered_action = None
            if accepted and self.live_output == "os_actions":
                if zone_meta and zone_meta.get("action") and zone_meta["action"] != "none":
                    if trigger_os_action(zone_meta["action"]):
                        triggered_action = zone_meta["action"]

            self.broadcast_threadsafe(
                {
                    "type": "prediction",
                    "zone_id": pred["zone_id"],
                    "confidence": round(pred["confidence"], 4),
                    "probs": {k: round(v, 4) for k, v in pred["probs"].items()},
                    "accepted": accepted,
                    "is_ignore": is_ignore,
                    "latency_ms": latency_ms,
                    "peak": round(peak, 4),
                    "spec": spec_img,
                    "triggered_action": triggered_action,
                    "ts": ts,
                }
            )
            return

        # Idle preview so the user still sees tap detection + spectrogram working
        self.broadcast_threadsafe(
            {
                "type": "tap_preview",
                "peak": round(peak, 4),
                "spec": spec_img,
                "ts": ts,
            }
        )

    def start_training(self) -> None:
        if self.training:
            return
        self.training = True
        self.mode = "idle"
        self.record_zone_id = None
        self.broadcast_threadsafe(self.snapshot())

        def _worker() -> None:
            try:
                def _progress(ep: int, total: int, tr_acc: float, va_acc: float) -> None:
                    self.broadcast_threadsafe(
                        {
                            "type": "train_progress",
                            "epoch": ep,
                            "total": total,
                            "train_acc": round(tr_acc * 100, 1),
                            "val_acc": round(va_acc * 100, 1),
                        }
                    )

                res = train_desksense(self.samples, epochs=55, progress_cb=_progress)
                self.model = res.model
                self.model_zone_ids = res.zone_ids
                self.model_info = {
                    "param_count": res.param_count,
                    "train_acc": round(res.train_acc * 100, 1),
                    "val_acc": round(res.val_acc * 100, 1),
                    "samples_used": res.samples_used,
                    "zone_ids": res.zone_ids,
                }
                save_checkpoint(CKPT_PATH, res, self.zones)
                self.mode = "live"
                self.broadcast_threadsafe({"type": "train_done", "model_info": self.model_info})
            except Exception as exc:
                self.broadcast_threadsafe({"type": "train_error", "error": str(exc)})
            finally:
                self.training = False
                self.broadcast_threadsafe(self.snapshot())

        threading.Thread(target=_worker, daemon=True).start()


state = AppState()


async def homepage(_request) -> HTMLResponse:
    return HTMLResponse(UI_PATH.read_text(encoding="utf-8"))


async def health(_request) -> JSONResponse:
    return JSONResponse({"ok": True, "audio": state.audio_info, "zones": len(state.zones)})


async def ws_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    state.clients.add(websocket)
    await websocket.send_text(json.dumps(state.snapshot()))
    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            cmd = msg.get("cmd")

            if cmd == "set_mode":
                state.mode = msg.get("mode", "idle")
                state.record_zone_id = msg.get("zone_id")
                if state.mode == "record":
                    state.record_armed_at = time.monotonic() + 0.35
            elif cmd == "undo_tap":
                zid = msg.get("zone_id") or state.record_zone_id
                if zid and zid in state.samples and state.samples[zid]:
                    state.samples[zid].pop()
            elif cmd == "set_live_output":
                state.live_output = msg.get("live_output", "drums")
            elif cmd == "set_confidence":
                state.confidence_threshold = float(msg.get("threshold", 0.60))
            elif cmd == "set_sensitivity":
                if state.audio:
                    state.audio.set_sensitivity(
                        float(msg.get("sensitivity", 7.0)),
                        float(msg["min_peak"]) if "min_peak" in msg else None,
                    )
            elif cmd == "set_device":
                dev_idx = int(msg["device_index"])
                state.start_audio(device_index=dev_idx)
            elif cmd == "clear_zone":
                zid = msg.get("zone_id")
                if zid in state.samples:
                    state.samples[zid].clear()
            elif cmd == "clear_all":
                for zid in state.samples:
                    state.samples[zid].clear()
                state.mode = "idle"
                state.record_zone_id = None
            elif cmd == "update_zone":
                zid = msg.get("zone_id")
                for z in state.zones:
                    if z["id"] == zid:
                        if "name" in msg:
                            z["name"] = str(msg["name"])[:24]
                        if "action" in msg:
                            z["action"] = str(msg["action"])
                        if "drum" in msg:
                            z["drum"] = str(msg["drum"])
            elif cmd == "train":
                state.start_training()
                continue

            await state._broadcast(json.dumps(state.snapshot()))
    except WebSocketDisconnect:
        state.clients.discard(websocket)
    except Exception:
        state.clients.discard(websocket)


@asynccontextmanager
async def lifespan(_app: Starlette):
    state.loop = asyncio.get_running_loop()
    state.start_audio()
    try:
        yield
    finally:
        state.stop_audio()


app = Starlette(
    routes=[
        Route("/", homepage),
        Route("/health", health),
        WebSocketRoute("/ws", ws_endpoint),
    ],
    lifespan=lifespan,
)
