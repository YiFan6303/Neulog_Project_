#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from farsense_capture_breath import BNR_THRESH, best_projection
from ml_features import (
    CAPTURE_DIR,
    DEFAULT_TEST_CAPTURE,
    TARGET_FS,
    WINDOW_SAMPLES,
    WINDOW_SECONDS,
    WINDOW_STEP_SAMPLES,
    build_feature_tensor,
    list_capture_paths,
    load_capture,
    split_capture_paths,
)


@dataclass(frozen=True)
class WaveformSample:
    features: np.ndarray
    target_waveform: np.ndarray
    session_name: str
    window_start_sec: float
    window_end_sec: float


def normalize_waveform(signal_1d: np.ndarray) -> np.ndarray:
    signal_1d = np.asarray(signal_1d, dtype=np.float32)
    if signal_1d.size == 0:
        return signal_1d
    centered = signal_1d - float(np.mean(signal_1d))
    std = float(np.std(centered))
    if std < 1e-6:
        return centered.astype(np.float32, copy=False)
    return (centered / std).astype(np.float32, copy=False)


def build_waveform_window_samples(
    capture: dict[str, object],
    window_samples: int = WINDOW_SAMPLES,
    step_samples: int = WINDOW_STEP_SAMPLES,
) -> list[WaveformSample]:
    features, _best_chain = build_feature_tensor(np.asarray(capture["scaled_csi"]))
    gt_resp = np.asarray(capture["gt_resp_resampled"], dtype=np.float32)
    session_name = Path(str(capture["path"])).name

    usable_len = min(len(features), len(gt_resp))
    features = features[:usable_len]
    gt_resp = gt_resp[:usable_len]
    if usable_len < window_samples:
        return []

    samples: list[WaveformSample] = []
    for start in range(0, usable_len - window_samples + 1, step_samples):
        end = start + window_samples
        gt_window = normalize_waveform(gt_resp[start:end])
        if np.std(gt_window) < 1e-6:
            continue
        samples.append(
            WaveformSample(
                features=features[start:end].copy(),
                target_waveform=gt_window.copy(),
                session_name=session_name,
                window_start_sec=float(start / TARGET_FS),
                window_end_sec=float((end - 1) / TARGET_FS),
            )
        )
    return samples


def pack_waveform_samples(samples: list[WaveformSample]) -> dict[str, np.ndarray]:
    if not samples:
        return {
            "X": np.zeros((0, WINDOW_SAMPLES, 60), dtype=np.float32),
            "y_wave": np.zeros((0, WINDOW_SAMPLES), dtype=np.float32),
            "session_names": np.asarray([], dtype="<U1"),
            "window_start_sec": np.zeros((0,), dtype=np.float32),
            "window_end_sec": np.zeros((0,), dtype=np.float32),
        }

    return {
        "X": np.stack([sample.features for sample in samples]).astype(np.float32, copy=False),
        "y_wave": np.stack([sample.target_waveform for sample in samples]).astype(np.float32, copy=False),
        "session_names": np.asarray([sample.session_name for sample in samples]),
        "window_start_sec": np.asarray([sample.window_start_sec for sample in samples], dtype=np.float32),
        "window_end_sec": np.asarray([sample.window_end_sec for sample in samples], dtype=np.float32),
    }


def weighted_farsense_waveform(window_ratio: np.ndarray) -> np.ndarray | None:
    projections: list[np.ndarray] = []
    bnrs: list[float] = []
    for sc in range(window_ratio.shape[1]):
        proj, _theta, bnr, _freqs, _fft = best_projection(window_ratio[:, sc])
        projections.append(np.asarray(proj, dtype=np.float32))
        bnrs.append(float(bnr))

    bnrs_arr = np.asarray(bnrs, dtype=np.float32)
    if not len(bnrs_arr):
        return None
    max_bnr = float(np.max(bnrs_arr))
    if max_bnr < 1e-10:
        return None

    good_idx = np.where(bnrs_arr >= BNR_THRESH * max_bnr)[0]
    if len(good_idx) == 0:
        return None

    weights = bnrs_arr[good_idx]
    stacked = np.stack([projections[int(idx)] for idx in good_idx]).astype(np.float32, copy=False)
    combined = np.average(stacked, axis=0, weights=weights)
    return normalize_waveform(combined)


__all__ = [
    "CAPTURE_DIR",
    "DEFAULT_TEST_CAPTURE",
    "TARGET_FS",
    "WINDOW_SECONDS",
    "WaveformSample",
    "build_feature_tensor",
    "build_waveform_window_samples",
    "list_capture_paths",
    "load_capture",
    "normalize_waveform",
    "pack_waveform_samples",
    "split_capture_paths",
    "weighted_farsense_waveform",
]
