# DeskSense

> **Yes, it's open source. Yes, the demo looks cool. My trained model is completely useless to you.** Its 42K parameters know my wooden desk, my room's echoes, and my knocks. Tap your own desk for about 30 seconds, then train your own tiny brain in about 4 seconds on CPU.

DeskSense turns knocks into drum hits and media controls using your laptop's built-in stereo microphones and $0 in extra hardware.

## Showcase

[Watch the 46-second DeskSense showcase (MP4)](https://github.com/aihehye/desksense/raw/master/assets/desksense_showcase.mp4)

## How It Works

Each knock produces a 120 ms stereo audio sample. A spectrogram captures how the desk resonates, and the timing and level differences between the two mics help locate the tap. The 42K-parameter PyTorch model learns from 6–8 taps per zone and predicts a zone in about 6 ms.

## Features

- Live desk map with tap locations, confidence bars, and a spectrogram
- Kick, snare, hi-hat, and clap from your desk
- Windows media controls for playback, track skipping, and volume
- An Ignore / Noise zone for pen drops, mouse clicks, and talking, plus undo for training taps

## Quick Start

Clone the repo, then run these commands from its root.

```bash
pip install -r requirements.txt
python run.py
```

1. Open [localhost:8765](http://127.0.0.1:8765) if the app hasn't opened it already.
2. Pick 2–4 zones and tap each spot 6–8 times. Add **Ignore / Noise** samples if needed.
3. Click **Train Tiny AI (~4s)**, then try your taps in **Live Mode**.
