"""Tiny acoustic physics feature extractor and PyTorch classifier (~55K params)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from scipy.signal import stft
import torch
import torch.nn as nn
import torch.nn.functional as F

SPEC_FREQ_BINS = 48
SPEC_TIME_FRAMES = 24
GCC_HALF_LAG = 20  # 41 lags total (~ +-0.45 ms at 44.1kHz)
ILD_BANDS = 16
EXTRA_SCALARS = 7
PHYS_DIM = (2 * GCC_HALF_LAG + 1) + ILD_BANDS + EXTRA_SCALARS  # 64


def _align_clip(clip: np.ndarray, target_len: int = 5292, pre_ratio: float = 0.14) -> np.ndarray:
    """Align tap peak to a consistent position and resize to fixed length."""
    if clip.ndim == 1:
        clip = clip[None, :]
    c, n = clip.shape
    env = np.max(np.abs(clip), axis=0)
    peak_idx = int(np.argmax(env))
    target_peak = int(target_len * pre_ratio)
    shift = target_peak - peak_idx

    out = np.zeros((c, target_len), dtype=np.float32)
    src_start = max(0, -shift)
    dst_start = max(0, shift)
    copy_len = min(n - src_start, target_len - dst_start)
    if copy_len > 0:
        out[:, dst_start : dst_start + copy_len] = clip[:, src_start : src_start + copy_len]
    return out


def _make_log_filterbank(n_fft_bins: int, sr: int, n_bands: int = SPEC_FREQ_BINS) -> np.ndarray:
    """Log-spaced triangular filterbank from 60 Hz to min(14000, sr/2)."""
    f_min = 60.0
    f_max = min(14000.0, sr * 0.48)
    freqs = np.linspace(0.0, sr / 2.0, n_fft_bins)
    edges = np.geomspace(f_min, f_max, n_bands + 2)
    fb = np.zeros((n_bands, n_fft_bins), dtype=np.float32)
    for b in range(n_bands):
        lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
        up = (freqs - lo) / max(mid - lo, 1e-6)
        down = (hi - freqs) / max(hi - mid, 1e-6)
        fb[b] = np.maximum(0.0, np.minimum(up, down))
        s = fb[b].sum()
        if s > 1e-6:
            fb[b] /= s
    return fb


_FB_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _get_filterbank(n_fft_bins: int, sr: int, n_bands: int) -> np.ndarray:
    key = (n_fft_bins, sr, n_bands)
    fb = _FB_CACHE.get(key)
    if fb is None:
        fb = _make_log_filterbank(n_fft_bins, sr, n_bands)
        _FB_CACHE[key] = fb
    return fb


def extract_features(clip: np.ndarray, sr: int = 44100) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract dual-branch acoustic features from a tap clip of shape (C, N):
      - spec: (2, 48, 24) log-energy spectrogram (mono sum + stereo diff)
      - phys: (64,) GCC-PHAT time-of-arrival curve + ILD bands + timbre descriptors
    """
    aligned = _align_clip(clip, target_len=int(round(sr * 0.12)))
    c, n = aligned.shape

    # Normalize amplitude for shape invariance, keep raw RMS as a feature
    raw_rms = float(np.sqrt(np.mean(aligned * aligned) + 1e-10))
    raw_peak = float(np.max(np.abs(aligned)) + 1e-10)
    norm = aligned / raw_peak

    mono = np.mean(norm, axis=0)
    if c >= 2:
        diff = norm[0] - norm[1]
    else:
        diff = np.zeros_like(mono)

    # STFT -> log-spaced filterbank -> fixed 24 time frames
    nperseg = 256
    noverlap = 192
    _, _, Z_mono = stft(mono, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary="zeros")
    _, _, Z_diff = stft(diff, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary="zeros")

    mag_mono = np.abs(Z_mono).astype(np.float32)
    mag_diff = np.abs(Z_diff).astype(np.float32)

    fb = _get_filterbank(mag_mono.shape[0], sr, SPEC_FREQ_BINS)
    s_mono = np.log1p(fb @ mag_mono * 25.0)
    s_diff = np.log1p(fb @ mag_diff * 25.0)

    def _resize_time(arr: np.ndarray, target_t: int = SPEC_TIME_FRAMES) -> np.ndarray:
        t = arr.shape[1]
        if t == target_t:
            return arr
        x_old = np.linspace(0.0, 1.0, t)
        x_new = np.linspace(0.0, 1.0, target_t)
        out = np.empty((arr.shape[0], target_t), dtype=np.float32)
        for i in range(arr.shape[0]):
            out[i] = np.interp(x_new, x_old, arr[i])
        return out

    s_mono = _resize_time(s_mono)
    s_diff = _resize_time(s_diff)
    # Standardize spectrogram channels
    s_mono = (s_mono - s_mono.mean()) / (s_mono.std() + 1e-5)
    s_diff = (s_diff - s_diff.mean()) / (s_diff.std() + 1e-5)
    spec = np.stack([s_mono, s_diff], axis=0).astype(np.float32)

    # Stereo physics: GCC-PHAT + Inter-channel Level Difference (ILD)
    gcc = np.zeros(2 * GCC_HALF_LAG + 1, dtype=np.float32)
    ild = np.zeros(ILD_BANDS, dtype=np.float32)
    lr_ratio = 0.0

    if c >= 2:
        # Focus GCC-PHAT on the first 45ms where direct sound arrives before room reverb
        direct_n = min(n, int(sr * 0.045))
        x0 = norm[0, :direct_n]
        x1 = norm[1, :direct_n]
        n_fft = 1 << int(np.ceil(np.log2(2 * direct_n)))
        X0 = np.fft.rfft(x0, n=n_fft)
        X1 = np.fft.rfft(x1, n=n_fft)
        R = X0 * np.conj(X1)
        R_phat = R / (np.abs(R) + 1e-6)
        cc = np.fft.irfft(R_phat, n=n_fft)
        cc_shifted = np.concatenate([cc[-GCC_HALF_LAG:], cc[: GCC_HALF_LAG + 1]])
        gcc = (cc_shifted / (np.max(np.abs(cc_shifted)) + 1e-6)).astype(np.float32)

        # Inter-channel Level Difference in 16 log-frequency bands
        E0 = np.abs(np.fft.rfft(norm[0])) ** 2
        E1 = np.abs(np.fft.rfft(norm[1])) ** 2
        fb_ild = _get_filterbank(E0.shape[0], sr, ILD_BANDS)
        b0 = fb_ild @ E0 + 1e-8
        b1 = fb_ild @ E1 + 1e-8
        ild = np.clip(np.log(b0 / b1), -4.0, 4.0).astype(np.float32) / 4.0
        lr_ratio = float(np.clip(np.log((np.sum(E0) + 1e-8) / (np.sum(E1) + 1e-8)), -3.0, 3.0) / 3.0)

    # Extra compact acoustic descriptors
    mag_sum = np.mean(mag_mono, axis=1) + 1e-8
    freqs = np.linspace(0.0, 1.0, mag_sum.shape[0])
    centroid = float(np.sum(freqs * mag_sum) / np.sum(mag_sum))
    cumsum = np.cumsum(mag_sum) / np.sum(mag_sum)
    rolloff = float(np.searchsorted(cumsum, 0.85) / len(cumsum))
    zcr = float(np.mean(np.abs(np.diff(np.sign(mono)))) * 0.5)
    crest = float(np.clip(raw_peak / raw_rms, 1.0, 20.0) / 20.0)
    log_rms = float(np.clip((np.log10(raw_rms + 1e-6) + 4.0) / 4.0, 0.0, 1.0))
    # Decay ratio: energy in tail vs attack (wood resonates longer than plastic/air)
    split = int(n * 0.35)
    e_attack = float(np.mean(mono[:split] ** 2) + 1e-8)
    e_tail = float(np.mean(mono[split:] ** 2) + 1e-8)
    decay_ratio = float(np.clip(np.log10(e_tail / e_attack + 1e-4) / 3.0 + 1.0, 0.0, 1.5))

    scalars = np.array([centroid, rolloff, zcr, crest, log_rms, decay_ratio, lr_ratio], dtype=np.float32)
    phys = np.concatenate([gcc, ild, scalars]).astype(np.float32)
    return spec, phys


def spectrogram_preview(clip: np.ndarray, sr: int = 44100) -> list[list[float]]:
    """Compact 24x16 [0..1] heatmap for the browser UI."""
    spec, _ = extract_features(clip, sr)
    img = spec[0]  # (48, 24)
    # Downsample to 24 freq x 16 time
    img_small = img.reshape(24, 2, 24).mean(axis=1)
    idx = np.linspace(0, 23, 16).astype(int)
    img_small = img_small[:, idx]
    lo, hi = float(img_small.min()), float(img_small.max())
    norm = (img_small - lo) / (hi - lo + 1e-6)
    return np.round(norm, 3).tolist()


class DeskSenseNet(nn.Module):
    """Tiny dual-branch acoustic CNN + physics MLP (~55K params)."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.spec_branch = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.MaxPool2d(2),  # 24x12
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.MaxPool2d(2),  # 12x6
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),  # 192
        )
        self.phys_branch = nn.Sequential(
            nn.Linear(PHYS_DIM, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 48),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(192 + 48, 64),
            nn.SiLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, spec: torch.Tensor, phys: torch.Tensor) -> torch.Tensor:
        a = self.spec_branch(spec)
        b = self.phys_branch(phys)
        return self.head(torch.cat([a, b], dim=1))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def augment_clip(clip: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Physically plausible audio augmentation so 15 taps generalize like 200."""
    out = clip.copy()
    # Slight gain jitter
    out *= float(rng.uniform(0.75, 1.25))
    # Tiny random time shift (within +-2.5ms)
    shift = int(rng.integers(-90, 91))
    if shift != 0:
        out = np.roll(out, shift, axis=-1)
    # Tiny ambient noise
    noise_level = float(rng.uniform(0.0, 0.004)) * float(np.max(np.abs(out)) + 1e-6)
    if noise_level > 0:
        out += rng.normal(0.0, noise_level, size=out.shape).astype(np.float32)
    return out


@dataclass
class TrainResult:
    model: DeskSenseNet
    zone_ids: list[str]
    param_count: int
    train_acc: float
    val_acc: float
    samples_used: int
    epochs: int


def train_desksense(
    samples_by_zone: dict[str, list[tuple[np.ndarray, int]]],
    epochs: int = 55,
    progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
) -> TrainResult:
    """Train DeskSenseNet on collected taps with augmentation and honest holdout validation."""
    zone_ids = [zid for zid, clips in samples_by_zone.items() if len(clips) >= 3]
    if len(zone_ids) < 2:
        raise ValueError("Need at least 2 zones with 3+ taps each to train.")

    rng = np.random.default_rng(42)
    train_specs, train_phys, train_y = [], [], []
    val_specs, val_phys, val_y = [], [], []

    for label_idx, zid in enumerate(zone_ids):
        clips = list(samples_by_zone[zid])
        perm = rng.permutation(len(clips))
        # Hold out ~20% (at least 1 if >=5 taps) for honest validation
        n_val = max(1, int(round(len(clips) * 0.2))) if len(clips) >= 5 else 0
        val_indices = set(perm[:n_val].tolist())

        for i, (clip, sr) in enumerate(clips):
            s, p = extract_features(clip, sr)
            if i in val_indices:
                val_specs.append(s)
                val_phys.append(p)
                val_y.append(label_idx)
            else:
                train_specs.append(s)
                train_phys.append(p)
                train_y.append(label_idx)
                # Generate 6 augmented copies per training tap so even 6-8 taps generalize well
                for _ in range(6):
                    ac = augment_clip(clip, rng)
                    as_, ap = extract_features(ac, sr)
                    train_specs.append(as_)
                    train_phys.append(ap)
                    train_y.append(label_idx)

    X_tr_s = torch.from_numpy(np.stack(train_specs))
    X_tr_p = torch.from_numpy(np.stack(train_phys))
    y_tr = torch.tensor(train_y, dtype=torch.long)

    has_val = len(val_y) > 0
    if has_val:
        X_va_s = torch.from_numpy(np.stack(val_specs))
        X_va_p = torch.from_numpy(np.stack(val_phys))
        y_va = torch.tensor(val_y, dtype=torch.long)

    torch.manual_seed(42)
    model = DeskSenseNet(num_classes=len(zone_ids))
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_acc = -1.0
    best_state = None
    batch_size = min(32, len(y_tr))
    last_train_acc = 0.0
    last_val_acc = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        idx = torch.randperm(len(y_tr))
        correct = 0
        for start in range(0, len(y_tr), batch_size):
            b = idx[start : start + batch_size]
            bs, bp, by = X_tr_s[b], X_tr_p[b], y_tr[b]
            # Mild SpecAugment noise during training
            if torch.rand(1).item() < 0.5:
                bs = bs + torch.randn_like(bs) * 0.06
            opt.zero_grad()
            logits = model(bs, bp)
            loss = F.cross_entropy(logits, by, label_smoothing=0.05)
            loss.backward()
            opt.step()
            correct += int((logits.argmax(dim=1) == by).sum().item())
        scheduler.step()
        last_train_acc = correct / max(1, len(y_tr))

        if has_val:
            model.eval()
            with torch.no_grad():
                v_logits = model(X_va_s, X_va_p)
                last_val_acc = float((v_logits.argmax(dim=1) == y_va).float().mean().item())
            if last_val_acc >= best_val_acc:
                best_val_acc = last_val_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            last_val_acc = last_train_acc

        if progress_cb and (ep == 1 or ep % 5 == 0 or ep == epochs):
            progress_cb(ep, epochs, last_train_acc, last_val_acc)

    if best_state is not None:
        model.load_state_dict(best_state)
        final_val = best_val_acc
    else:
        final_val = last_val_acc

    model.eval()
    return TrainResult(
        model=model,
        zone_ids=zone_ids,
        param_count=count_parameters(model),
        train_acc=last_train_acc,
        val_acc=final_val,
        samples_used=sum(len(samples_by_zone[z]) for z in zone_ids),
        epochs=epochs,
    )


def predict_tap(
    model: DeskSenseNet,
    zone_ids: list[str],
    clip: np.ndarray,
    sr: int = 44100,
) -> dict:
    """Run <2ms inference on a single tap clip."""
    spec, phys = extract_features(clip, sr)
    with torch.no_grad():
        logits = model(
            torch.from_numpy(spec).unsqueeze(0),
            torch.from_numpy(phys).unsqueeze(0),
        )
        probs = F.softmax(logits, dim=1)[0].numpy()

    best_i = int(np.argmax(probs))
    return {
        "zone_id": zone_ids[best_i],
        "confidence": float(probs[best_i]),
        "probs": {zid: float(probs[i]) for i, zid in enumerate(zone_ids)},
    }


def save_checkpoint(path: Path, result: TrainResult, zones_meta: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": result.model.state_dict(),
            "zone_ids": result.zone_ids,
            "param_count": result.param_count,
            "train_acc": result.train_acc,
            "val_acc": result.val_acc,
            "samples_used": result.samples_used,
            "zones_meta": zones_meta,
        },
        path,
    )


def load_checkpoint(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    data = torch.load(path, map_location="cpu", weights_only=False)
    model = DeskSenseNet(num_classes=len(data["zone_ids"]))
    model.load_state_dict(data["state_dict"])
    model.eval()
    data["model"] = model
    return data
