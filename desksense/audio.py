"""Real-time multi-channel audio capture and adaptive tap onset detector."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import sounddevice as sd


@dataclass
class AudioDeviceInfo:
    index: int
    name: str
    channels: int
    samplerate: int
    is_default: bool
    hostapi: str = ""
    raw_capable: bool = False


def list_input_devices() -> list[AudioDeviceInfo]:
    """Return usable input devices, preferring Windows WASAPI multi-channel arrays for raw stereo."""
    default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    hostapis = sd.query_hostapis()
    raw = sd.query_devices()
    devices: list[AudioDeviceInfo] = []
    seen_keys: set[str] = set()

    for idx, d in enumerate(raw):
        ch = int(d.get("max_input_channels", 0))
        if ch <= 0:
            continue
        name = str(d.get("name", f"Device {idx}")).strip()
        lower = name.lower()
        if "steam streaming" in lower or "pc speaker" in lower or "stereo mix" in lower:
            continue
        api_name = str(hostapis[int(d.get("hostapi", 0))]["name"])
        # Skip WDM-KS (doesn't play nicely with all callbacks on some drivers)
        if "wdm-ks" in api_name.lower():
            continue
        sr = int(round(float(d.get("default_samplerate", 44100))))
        is_wasapi = "wasapi" in api_name.lower()
        key = f"{name}|{api_name}|{min(ch, 2)}|{sr}"
        if key in seen_keys:
            continue
        seen_keys.add(key)
        display_name = f"{name} [RAW WASAPI]" if is_wasapi else f"{name} [{api_name}]"
        devices.append(
            AudioDeviceInfo(
                index=idx,
                name=display_name,
                channels=min(ch, 2),
                samplerate=sr,
                is_default=(idx == default_in),
                hostapi=api_name,
                raw_capable=is_wasapi,
            )
        )

    def sort_key(dev: AudioDeviceInfo) -> tuple[int, int, int, int]:
        lower = dev.name.lower()
        is_array = 1 if ("microphone array" in lower or "smart sound" in lower) else 0
        return (
            -(1 if (dev.raw_capable and is_array) else 0),
            -is_array,
            -(1 if dev.channels >= 2 else 0),
            -(1 if dev.is_default else 0),
        )

    devices.sort(key=sort_key)
    return devices


def pick_best_device() -> Optional[AudioDeviceInfo]:
    devs = list_input_devices()
    return devs[0] if devs else None


class TapDetectorStream:
    """Continuously listens to the mic, detects sharp desk knocks, and emits 120ms clips."""

    def __init__(
        self,
        on_tap: Callable[[np.ndarray, int, float], None],
        on_meter: Optional[Callable[[float, float, list[float]], None]] = None,
        device_index: Optional[int] = None,
        sensitivity: float = 7.0,
        min_peak: float = 0.010,
    ) -> None:
        self.on_tap = on_tap
        self.on_meter = on_meter
        self.device_index = device_index
        self.sensitivity = float(sensitivity)  # 1 (firm knocks) .. 10 (ultra light taps)
        self.min_peak = float(min_peak)

        self.samplerate: int = 44100
        self.channels: int = 2
        self.device_name: str = "Unknown"

        # Capture window: 20ms pre-trigger + 100ms post-trigger = 120ms
        self.pre_ms = 20
        self.post_ms = 100
        self.cooldown_s = 0.15

        self._stream: Optional[sd.InputStream] = None
        self._lock = threading.Lock()
        self._ring: deque[np.ndarray] = deque()
        self._ring_samples = 0
        self._max_ring_samples = 44100

        self._noise_floor = 0.004
        self._pending_post = 0
        self._capture_chunks: list[np.ndarray] = []
        self._capture_peak = 0.0
        self._last_tap_time = 0.0
        self._last_meter_time = 0.0
        self._running = False

    def start(self, device_index: Optional[int] = None) -> dict:
        self.stop()
        if device_index is not None:
            self.device_index = device_index

        devs = list_input_devices()
        chosen: Optional[AudioDeviceInfo] = None
        if self.device_index is not None:
            for d in devs:
                if d.index == self.device_index:
                    chosen = d
                    break
        if chosen is None:
            chosen = devs[0] if devs else None

        if chosen is None:
            raise RuntimeError("No input microphone found on this machine.")

        self.device_index = chosen.index
        self.device_name = chosen.name
        self.samplerate = chosen.samplerate
        self.channels = chosen.channels

        self._pre_samples = int(self.samplerate * self.pre_ms / 1000)
        self._post_samples = int(self.samplerate * self.post_ms / 1000)
        self._window_samples = self._pre_samples + self._post_samples
        self._max_ring_samples = max(self._window_samples * 3, int(self.samplerate * 0.5))

        with self._lock:
            self._ring.clear()
            self._ring_samples = 0
            self._pending_post = 0
            self._capture_chunks.clear()
            self._noise_floor = 0.004

        blocksize = max(256, int(self.samplerate * 0.01))  # ~10ms blocks
        # Keep Shared Mode by default so voice apps like Wispr Flow / Discord never lose mic access.
        self._stream = sd.InputStream(
            device=self.device_index,
            channels=self.channels,
            samplerate=self.samplerate,
            blocksize=blocksize,
            dtype="float32",
            callback=self._audio_callback,
        )
        self._stream.start()
        self._running = True
        return {
            "device_index": self.device_index,
            "device_name": self.device_name,
            "channels": self.channels,
            "samplerate": self.samplerate,
            "raw_mode": False,
        }

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def set_sensitivity(self, sensitivity: float, min_peak: Optional[float] = None) -> None:
        # User-friendly 1..10 scale (10 = hears very soft finger taps, 1 = only loud knocks)
        s = float(np.clip(sensitivity, 1.0, 10.0))
        self.sensitivity = s
        if min_peak is not None:
            self.min_peak = float(np.clip(min_peak, 0.003, 0.25))
        else:
            # Map 10 -> 0.005 (very soft tap), 7 -> 0.010, 1 -> 0.060 (hard knock)
            self.min_peak = float(0.065 * (0.075 ** ((s - 1.0) / 9.0)))

    def _noise_multiplier(self) -> float:
        # Map 10 -> 2.4x noise floor (ultra sensitive), 7 -> 3.6x, 1 -> 9.0x
        return float(9.0 - (self.sensitivity - 1.0) * (6.6 / 9.0))

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if not self._running:
            return

        block = indata.copy()  # shape: (frames, channels)
        if block.ndim == 1:
            block = block[:, None]

        mono = np.mean(block, axis=1)
        rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
        peak = float(np.max(np.abs(block)))
        now = time.monotonic()

        with self._lock:
            self._ring.append(block)
            self._ring_samples += frames
            while self._ring_samples > self._max_ring_samples and len(self._ring) > 1:
                dropped = self._ring.popleft()
                self._ring_samples -= dropped.shape[0]

            # Emit meter ~20Hz
            if self.on_meter and (now - self._last_meter_time) >= 0.05:
                self._last_meter_time = now
                # Downsample mono waveform to 32 points for crisp live visualizer
                step = max(1, len(mono) // 32)
                wave = mono[::step][:32].tolist()
                try:
                    self.on_meter(rms, self._noise_floor, wave)
                except Exception:
                    pass

            # If currently collecting post-trigger samples for a detected tap
            if self._pending_post > 0:
                self._capture_chunks.append(block)
                self._pending_post -= frames
                self._capture_peak = max(self._capture_peak, peak)
                if self._pending_post <= 0:
                    full = np.concatenate(self._capture_chunks, axis=0)
                    # Trim or pad to exact window size
                    if full.shape[0] >= self._window_samples:
                        clip = full[: self._window_samples]
                    else:
                        pad = np.zeros((self._window_samples - full.shape[0], self.channels), dtype=np.float32)
                        clip = np.concatenate([full, pad], axis=0)
                    captured_peak = self._capture_peak
                    self._capture_chunks.clear()
                    self._pending_post = 0
                    # Fire callback outside heavy work (keep audio callback fast)
                    threading.Thread(
                        target=self.on_tap,
                        args=(clip.T.copy(), self.samplerate, captured_peak),  # shape: (C, N)
                        daemon=True,
                    ).start()
                return

            # Check for sharp knock/tap onset (works even on quiet finger taps)
            threshold = max(self.min_peak, self._noise_floor * self._noise_multiplier())
            if peak >= threshold and (now - self._last_tap_time) >= self.cooldown_s:
                self._last_tap_time = now
                # Grab pre-trigger audio from ring buffer
                ring_cat = np.concatenate(list(self._ring), axis=0)
                # Align onset to peak inside current block
                onset_in_block = int(np.argmax(np.max(np.abs(block), axis=1)))
                total_len = ring_cat.shape[0]
                onset_idx = total_len - frames + onset_in_block
                start_idx = max(0, onset_idx - self._pre_samples)
                pre_and_cur = ring_cat[start_idx:]

                self._capture_chunks = [pre_and_cur]
                self._capture_peak = peak
                needed = self._window_samples - pre_and_cur.shape[0]
                if needed <= 0:
                    clip = pre_and_cur[: self._window_samples]
                    self._capture_chunks.clear()
                    self._pending_post = 0
                    threading.Thread(
                        target=self.on_tap,
                        args=(clip.T.copy(), self.samplerate, peak),
                        daemon=True,
                    ).start()
                else:
                    self._pending_post = needed
            else:
                # Slowly adapt ambient noise floor when quiet
                alpha = 0.04 if rms < self._noise_floor * 2.5 else 0.005
                self._noise_floor = (1.0 - alpha) * self._noise_floor + alpha * rms
                self._noise_floor = float(np.clip(self._noise_floor, 0.0005, 0.15))
