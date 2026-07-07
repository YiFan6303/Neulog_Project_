#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Utilities for building machine-learning datasets from recorded CSI captures.

This module follows the same signal assumptions as the respiration-monitoring
pipeline: 3x3 Intel CSI, a static seated subject, and respiration-focused
analysis based on uniformly sampled 100 Hz windows.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, savgol_filter


ROOT = Path(__file__).resolve().parent
CAPTURE_DIR = ROOT / "captures"
DEFAULT_TEST_CAPTURE = "session_0025.npz"

TARGET_FS = 100.0
WINDOW_SECONDS = 12.0
WINDOW_SAMPLES = int(TARGET_FS * WINDOW_SECONDS)
WINDOW_STEP_SECONDS = 1.0
WINDOW_STEP_SAMPLES = int(TARGET_FS * WINDOW_STEP_SECONDS)

BREATH_MIN_BPM = 10.0
BREATH_MAX_BPM = 37.0
BREATH_MIN_HZ = BREATH_MIN_BPM / 60.0
BREATH_MAX_HZ = BREATH_MAX_BPM / 60.0

N_TX = 3
N_RX = 3
N_SUBCARRIERS = 30
CHAIN_CANDIDATES = [
    (tx, rx_a, rx_b)
    for tx in range(N_TX)
    for rx_a, rx_b in combinations(range(N_RX), 2)
]

SG_WINDOW = 51
SG_POLY = 3


def ensure_csiread_importable() -> None:
    venv_site = ROOT / ".venv_serial" / "Lib" / "site-packages"
    if venv_site.exists():
        sys.path = [str(venv_site)] + [p for p in sys.path if ".offline_runtime" not in p]


ensure_csiread_importable()

import csiread  # noqa: E402


@dataclass(frozen=True)
class WindowSample:
    features: np.ndarray
    label_bpm: float
    session_name: str
    window_start_sec: float
    window_end_sec: float
    gt_quality: float


def list_capture_paths(capture_dir: Path = CAPTURE_DIR) -> list[Path]:
    paths = sorted(capture_dir.glob("session_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No capture files found in {capture_dir}")
    return paths


def split_capture_paths(
    capture_paths: list[Path],
    test_capture_name: str = DEFAULT_TEST_CAPTURE,
    val_ratio: float = 0.2,
) -> dict[str, list[Path]]:
    test_paths = [path for path in capture_paths if path.name == test_capture_name]
    if len(test_paths) != 1:
        raise ValueError(f"Expected exactly one test capture named {test_capture_name}")

    remaining = [path for path in capture_paths if path.name != test_capture_name]
    if len(remaining) < 2:
        raise ValueError("Need at least two non-test captures to create train/val splits.")

    val_count = max(1, int(round(len(remaining) * float(val_ratio))))
    val_count = min(val_count, len(remaining) - 1)

    val_paths = remaining[-val_count:]
    train_paths = remaining[:-val_count]

    return {
        "train": train_paths,
        "val": val_paths,
        "test": test_paths,
    }


def load_capture(path: Path) -> dict[str, object]:
    data = np.load(path, allow_pickle=False)
    packet_blob = data["packet_blob"].tobytes()
    packet_offsets = data["packet_offsets"]
    packet_lengths = data["packet_lengths"]
    packet_ts = np.asarray(data["packet_ts"], dtype=float)
    gt_resp = np.asarray(data["gt_resp"], dtype=float)
    gt_ts = np.asarray(data["gt_ts"], dtype=float)
    meta = json.loads(str(data["meta"]))

    parser = csiread.Intel(None, N_TX, N_RX)
    scaled_frames: list[np.ndarray] = []
    valid_ts: list[float] = []

    for idx in range(len(packet_offsets)):
        offset = int(packet_offsets[idx])
        length = int(packet_lengths[idx])
        payload = packet_blob[offset : offset + length]
        if parser.pmsg(payload) != 0xBB:
            continue
        scaled_frames.append(parser.get_scaled_csi()[0][:N_SUBCARRIERS, :, :].copy())
        valid_ts.append(float(packet_ts[idx]))

    if not scaled_frames:
        raise RuntimeError(f"No valid CSI frames found in {path.name}")

    raw_ts = np.asarray(valid_ts, dtype=float)
    raw_csi = np.asarray(scaled_frames, dtype=np.complex128)
    sample_ts, sample_csi = downsample_frames_to_100hz(raw_ts, raw_csi, TARGET_FS)
    gt_resampled_ts, gt_resampled = resample_real_series(gt_ts, gt_resp, TARGET_FS)

    return {
        "path": path,
        "meta": meta,
        "packet_ts_raw": raw_ts,
        "scaled_csi_raw": raw_csi,
        "packet_ts": sample_ts,
        "scaled_csi": sample_csi,
        "gt_ts": gt_ts,
        "gt_resp": gt_resp,
        "gt_ts_resampled": gt_resampled_ts,
        "gt_resp_resampled": gt_resampled,
    }


def downsample_frames_to_100hz(
    ts_seconds: np.ndarray,
    frames: np.ndarray,
    target_fs: float = TARGET_FS,
) -> tuple[np.ndarray, np.ndarray]:
    rel_ts = np.asarray(ts_seconds, dtype=float) - float(ts_seconds[0])
    keep = np.ones(len(rel_ts), dtype=bool)
    keep[1:] = np.diff(rel_ts) > 1e-6
    rel_ts = rel_ts[keep]
    frames = np.asarray(frames)[keep]

    duration = rel_ts[-1]
    target_ts = np.arange(0.0, duration, 1.0 / target_fs, dtype=float)
    if len(target_ts) < 10:
        raise ValueError("Not enough valid samples after 100 Hz downsampling.")

    selected_indices = []
    cursor = 0
    last_idx = len(rel_ts) - 1
    for target in target_ts:
        while cursor < last_idx and rel_ts[cursor] < target:
            cursor += 1
        if cursor > 0 and abs(rel_ts[cursor - 1] - target) <= abs(rel_ts[cursor] - target):
            chosen = cursor - 1
        else:
            chosen = cursor
        selected_indices.append(chosen)

    selected_indices = np.asarray(selected_indices, dtype=int)
    return target_ts, frames[selected_indices]


def resample_real_series(
    ts_seconds: np.ndarray,
    data: np.ndarray,
    target_fs: float = TARGET_FS,
) -> tuple[np.ndarray, np.ndarray]:
    if len(ts_seconds) == 0 or len(data) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    rel_ts = np.asarray(ts_seconds, dtype=float) - float(ts_seconds[0])
    keep = np.ones(len(rel_ts), dtype=bool)
    keep[1:] = np.diff(rel_ts) > 1e-6
    rel_ts = rel_ts[keep]
    data = np.asarray(data, dtype=float)[keep]

    duration = rel_ts[-1] if len(rel_ts) else 0.0
    target_ts = np.arange(0.0, duration, 1.0 / target_fs, dtype=float)
    if len(target_ts) == 0:
        return target_ts, np.array([], dtype=float)
    return target_ts, np.interp(target_ts, rel_ts, data)


def extract_chain_ratio_series(scaled_csi: np.ndarray, chain: tuple[int, int, int]) -> np.ndarray:
    tx, rx_a, rx_b = chain
    numerator = scaled_csi[:, :, rx_a, tx]
    denominator = scaled_csi[:, :, rx_b, tx]

    ratio = np.zeros_like(numerator, dtype=np.complex128)
    valid_den = np.abs(denominator) >= 1e-9
    np.divide(numerator, denominator, out=ratio, where=valid_den)

    mask = (
        np.isnan(ratio.real)
        | np.isnan(ratio.imag)
        | (~valid_den)
        | (np.abs(ratio.real) > 1e3)
        | (np.abs(ratio.imag) > 1e3)
    )
    ratio = ratio.astype(np.complex128, copy=True)
    ratio[mask] = 0.0
    return ratio


def sg_smooth_complex(z: np.ndarray, win: int = SG_WINDOW, poly: int = SG_POLY) -> np.ndarray:
    if len(z) < win:
        return z.copy()
    return savgol_filter(np.real(z), win, poly) + 1j * savgol_filter(np.imag(z), win, poly)


def build_feature_tensor(
    scaled_csi: np.ndarray,
    smooth: bool = True,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """
    Convert one resampled capture into a [time, channels] float32 tensor.

    To keep the dataset aligned with the respiration-monitoring pipeline, one
    best chain ratio is first selected for the whole session. All 30
    subcarriers from that chain are then retained and stored as real/imaginary
    channels.
    """
    best_chain = select_best_chain_by_band_energy(scaled_csi)
    ratio = extract_chain_ratio_series(scaled_csi, best_chain)
    if smooth:
        for sc in range(ratio.shape[1]):
            ratio[:, sc] = sg_smooth_complex(ratio[:, sc])

    features = np.concatenate([np.real(ratio), np.imag(ratio)], axis=1).astype(np.float32, copy=False)
    return standardize_channels(features), best_chain


def standardize_channels(features: np.ndarray) -> np.ndarray:
    mean = np.mean(features, axis=0, keepdims=True)
    std = np.std(features, axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return ((features - mean) / std).astype(np.float32, copy=False)


def estimate_bpm_from_gt_window(gt_window: np.ndarray, target_fs: float = TARGET_FS) -> tuple[float | None, float]:
    """
    Estimate respiration BPM from the GT respiration window.

    Returns (bpm, quality), where quality is a simple band-energy score.
    """
    gt_window = np.asarray(gt_window, dtype=float)
    if len(gt_window) < 32 or np.allclose(np.std(gt_window), 0.0):
        return None, 0.0

    centered = gt_window - np.mean(gt_window)
    fft_mag = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(len(centered), d=1.0 / target_fs)
    band_mask = (freqs >= BREATH_MIN_HZ) & (freqs <= BREATH_MAX_HZ)
    if not np.any(band_mask):
        return None, 0.0

    band_mag = fft_mag[band_mask]
    band_freqs = freqs[band_mask]
    if np.max(band_mag) <= 1e-9:
        return None, 0.0

    peak_idx = int(np.argmax(band_mag))
    bpm = float(band_freqs[peak_idx] * 60.0)
    quality = float(np.max(band_mag) / (np.sum(fft_mag) + 1e-9))
    return bpm, quality


def count_resp_peaks(gt_window: np.ndarray, target_fs: float = TARGET_FS) -> float | None:
    gt_window = np.asarray(gt_window, dtype=float)
    if len(gt_window) < 32:
        return None

    centered = gt_window - np.mean(gt_window)
    min_distance = max(1, int(target_fs * 60.0 / BREATH_MAX_BPM))
    peaks, _ = find_peaks(centered, distance=min_distance)
    duration_sec = len(gt_window) / target_fs
    if duration_sec <= 0 or len(peaks) < 2:
        return None
    return float(len(peaks) * 60.0 / duration_sec)


def build_window_samples(
    capture: dict[str, object],
    window_samples: int = WINDOW_SAMPLES,
    step_samples: int = WINDOW_STEP_SAMPLES,
    min_gt_quality: float = 0.02,
) -> list[WindowSample]:
    features, _best_chain = build_feature_tensor(np.asarray(capture["scaled_csi"]))
    gt_resp = np.asarray(capture["gt_resp_resampled"], dtype=float)
    session_name = Path(str(capture["path"])).name

    usable_len = min(len(features), len(gt_resp))
    features = features[:usable_len]
    gt_resp = gt_resp[:usable_len]
    if usable_len < window_samples:
        return []

    samples: list[WindowSample] = []
    for start in range(0, usable_len - window_samples + 1, step_samples):
        end = start + window_samples
        gt_window = gt_resp[start:end]
        bpm_fft, quality = estimate_bpm_from_gt_window(gt_window, TARGET_FS)
        bpm_peaks = count_resp_peaks(gt_window, TARGET_FS)

        label_bpm = bpm_fft if bpm_fft is not None else bpm_peaks
        if label_bpm is None or quality < min_gt_quality:
            continue

        sample = WindowSample(
            features=features[start:end].copy(),
            label_bpm=float(label_bpm),
            session_name=session_name,
            window_start_sec=float(start / TARGET_FS),
            window_end_sec=float((end - 1) / TARGET_FS),
            gt_quality=float(quality),
        )
        samples.append(sample)

    return samples


def pack_samples(samples: list[WindowSample]) -> dict[str, np.ndarray]:
    if not samples:
        return {
            "X": np.zeros((0, WINDOW_SAMPLES, N_SUBCARRIERS * 2), dtype=np.float32),
            "y": np.zeros((0,), dtype=np.float32),
            "session_names": np.asarray([], dtype="<U1"),
            "window_start_sec": np.zeros((0,), dtype=np.float32),
            "window_end_sec": np.zeros((0,), dtype=np.float32),
            "gt_quality": np.zeros((0,), dtype=np.float32),
        }

    return {
        "X": np.stack([sample.features for sample in samples]).astype(np.float32, copy=False),
        "y": np.asarray([sample.label_bpm for sample in samples], dtype=np.float32),
        "session_names": np.asarray([sample.session_name for sample in samples]),
        "window_start_sec": np.asarray([sample.window_start_sec for sample in samples], dtype=np.float32),
        "window_end_sec": np.asarray([sample.window_end_sec for sample in samples], dtype=np.float32),
        "gt_quality": np.asarray([sample.gt_quality for sample in samples], dtype=np.float32),
    }


def compute_band_energy_ratio(signal_1d: np.ndarray, target_fs: float = TARGET_FS) -> float:
    centered = np.asarray(signal_1d, dtype=float) - float(np.mean(signal_1d))
    if len(centered) < 32 or np.allclose(np.std(centered), 0.0):
        return 0.0

    fft_mag = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(len(centered), d=1.0 / target_fs)
    total_energy = float(np.sum(fft_mag ** 2))
    if total_energy <= 1e-9:
        return 0.0

    band_mask = (freqs >= BREATH_MIN_HZ) & (freqs <= BREATH_MAX_HZ)
    if not np.any(band_mask):
        return 0.0
    band_energy = float(np.sum(fft_mag[band_mask] ** 2))
    return band_energy / total_energy


def select_best_chain_by_band_energy(scaled_csi: np.ndarray) -> tuple[int, int, int]:
    best_chain = CHAIN_CANDIDATES[0]
    best_score = -1.0

    for chain in CHAIN_CANDIDATES:
        ratio = extract_chain_ratio_series(scaled_csi, chain)
        chain_score = 0.0
        for sc in range(ratio.shape[1]):
            smooth_ratio = sg_smooth_complex(ratio[:, sc])
            chain_score += compute_band_energy_ratio(np.real(smooth_ratio), TARGET_FS)
            chain_score += compute_band_energy_ratio(np.imag(smooth_ratio), TARGET_FS)

        if chain_score > best_score:
            best_score = chain_score
            best_chain = chain

    return best_chain
