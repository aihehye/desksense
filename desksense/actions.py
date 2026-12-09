"""Optional Windows OS shortcut triggers (zero extra dependencies via ctypes)."""

from __future__ import annotations

import ctypes
import sys

# Windows Virtual-Key codes for media controls
VK_MAP = {
    "play_pause": 0xB3,   # VK_MEDIA_PLAY_PAUSE
    "next_track": 0xB0,   # VK_MEDIA_NEXT_TRACK
    "prev_track": 0xB1,   # VK_MEDIA_PREV_TRACK
    "vol_up": 0xAF,       # VK_VOLUME_UP
    "vol_down": 0xAE,     # VK_VOLUME_DOWN
    "vol_mute": 0xAD,     # VK_VOLUME_MUTE
}

ACTION_LABELS = {
    "none": "Radar Only",
    "play_pause": "Play / Pause",
    "next_track": "Next Track",
    "prev_track": "Prev Track",
    "vol_up": "Volume Up",
    "vol_down": "Volume Down",
    "vol_mute": "Mute",
}


def trigger_os_action(action_key: str) -> bool:
    """Fire a real Windows media key press if enabled."""
    if sys.platform != "win32":
        return False
    vk = VK_MAP.get(action_key)
    if vk is None:
        return False
    try:
        user32 = ctypes.windll.user32
        KEYEVENTF_EXTENDEDKEY = 0x0001
        KEYEVENTF_KEYUP = 0x0002
        user32.keybd_event(vk, 0, KEYEVENTF_EXTENDEDKEY, 0)
        user32.keybd_event(vk, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
        return True
    except Exception:
        return False
