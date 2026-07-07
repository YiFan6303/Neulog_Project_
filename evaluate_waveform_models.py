#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ml_features import TARGET_FS, extract_chain_ratio_series, select_best_chain_by_band_energy
from waveform_features import DEFAULT_TEST_CAPTURE, load_capture, normalize_waveform, weighted_farsense_waveform


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = ROOT / "ml_wave_dataset"
DEFAULT_RUNS_DIR = ROOT / "ml_runs"
DEFAULT_OUTPUT_DIR = ROOT / "ml_runs" / "waveform_eval"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate waveform regression against FarSense-style baseline.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--test-capture", default=DEFAULT_TEST_CAPTURE)
    return parser.parse_args()


def waveform_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_pred = align_waveform_sign(y_true, y_pred)[0]
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    mae = float(np.mean(np.abs(y_pred - y_true)))
    corr_values = []
    for idx in range(len(y_true)):
        a = y_true[idx]
        b = y_pred[idx]
        if np.std(a) < 1e-6 or np.std(b) < 1e-6:
            continue
        corr_values.append(float(np.corrcoef(a, b)[0, 1]))
    corr = float(np.mean(corr_values)) if corr_values else float("nan")
    return {"mae": mae, "rmse": rmse, "mean_corr": corr}


def align_waveform_sign(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, float]:
    aligned = np.asarray(y_pred, dtype=np.float32).copy()
    flips = 0
    for idx in range(min(len(y_true), len(aligned))):
        ref = np.asarray(y_true[idx], dtype=np.float32)
        pred = np.asarray(aligned[idx], dtype=np.float32)
        if np.std(ref) < 1e-6 or np.std(pred) < 1e-6:
            continue
        corr = float(np.corrcoef(ref, pred)[0, 1])
        if np.isnan(corr):
            continue
        if corr < 0.0:
            aligned[idx] = -pred
            flips += 1
    flip_ratio = flips / max(1, len(aligned))
    return aligned, float(flip_ratio)


def estimate_bpm_from_waveform_batch(y_wave: np.ndarray) -> np.ndarray:
    values = []
    for row in np.asarray(y_wave, dtype=np.float32):
        centered = row - float(np.mean(row))
        freqs = np.fft.rfftfreq(len(centered), d=1.0 / TARGET_FS)
        mag = np.abs(np.fft.rfft(centered))
        mask = (freqs >= 10.0 / 60.0) & (freqs <= 37.0 / 60.0)
        if not np.any(mask):
            values.append(np.nan)
            continue
        bpm = float(freqs[mask][int(np.argmax(mag[mask]))] * 60.0)
        values.append(bpm)
    return np.asarray(values, dtype=np.float32)


def build_farsense_wave_predictions(dataset_dir: Path, test_capture: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    test_npz = np.load(dataset_dir / "test.npz", allow_pickle=False)
    y_true = np.asarray(test_npz["y_wave"], dtype=np.float32)
    start_secs = np.asarray(test_npz["window_start_sec"], dtype=np.float32)

    capture = load_capture(ROOT / "captures" / test_capture)
    scaled_csi = np.asarray(capture["scaled_csi"], dtype=np.complex128)
    gt_resp = np.asarray(capture["gt_resp_resampled"], dtype=np.float32)
    best_chain = tuple(int(v) for v in select_best_chain_by_band_energy(scaled_csi))
    ratio = extract_chain_ratio_series(scaled_csi, best_chain)

    window_samples = y_true.shape[1]
    preds = []
    gt_windows = []
    for idx, start_sec in enumerate(start_secs):
        start = int(round(float(start_sec) * TARGET_FS))
        end = start + window_samples
        if end > len(ratio) or end > len(gt_resp):
            break
        pred = weighted_farsense_waveform(ratio[start:end])
        if pred is None:
            pred = np.zeros(window_samples, dtype=np.float32)
        preds.append(pred)
        gt_windows.append(normalize_waveform(gt_resp[start:end]))

    y_true_aligned = np.stack(gt_windows).astype(np.float32, copy=False)
    y_pred = np.stack(preds).astype(np.float32, copy=False)
    return y_true_aligned, y_pred, start_secs[: len(y_pred)]


def save_preview_figure(
    output_dir: Path,
    start_secs: np.ndarray,
    y_true: np.ndarray,
    y_pred_far: np.ndarray,
    y_pred_lstm: np.ndarray,
) -> Path:
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=False)

    pick = int(len(y_true) // 2)
    t = np.arange(y_true.shape[1], dtype=float) / TARGET_FS
    axes[0].plot(t, y_true[pick], label="GT waveform", color="black", linewidth=1.2)
    axes[0].plot(t, y_pred_far[pick], label="FarSense-style waveform", color="#3b82f6", linewidth=1.0)
    axes[0].plot(t, y_pred_lstm[pick], label="CNN+LSTM waveform", color="#16a34a", linewidth=1.0)
    axes[0].set_title(f"Example 12 s waveform window starting at {start_secs[pick]:.1f} s")
    axes[0].set_ylabel("Normalized amplitude")
    axes[0].grid(True, linestyle="--", alpha=0.25)
    axes[0].legend(loc="upper right")

    corr_far = [np.corrcoef(a, b)[0, 1] if np.std(a) > 1e-6 and np.std(b) > 1e-6 else np.nan for a, b in zip(y_true, y_pred_far)]
    corr_lstm = [np.corrcoef(a, b)[0, 1] if np.std(a) > 1e-6 and np.std(b) > 1e-6 else np.nan for a, b in zip(y_true, y_pred_lstm)]
    axes[1].plot(start_secs[: len(corr_far)], corr_far, label="FarSense-style", color="#3b82f6", linewidth=1.0)
    axes[1].plot(start_secs[: len(corr_lstm)], corr_lstm, label="CNN+LSTM", color="#16a34a", linewidth=1.0)
    axes[1].set_title("Window-level waveform correlation against GT")
    axes[1].set_ylabel("Pearson r")
    axes[1].grid(True, linestyle="--", alpha=0.25)
    axes[1].legend(loc="lower right")

    bpm_true = estimate_bpm_from_waveform_batch(y_true)
    bpm_far = estimate_bpm_from_waveform_batch(y_pred_far)
    bpm_lstm = estimate_bpm_from_waveform_batch(y_pred_lstm)
    axes[2].plot(start_secs[: len(bpm_true)], bpm_true, label="GT-derived BPM", color="black", linewidth=1.2)
    axes[2].plot(start_secs[: len(bpm_far)], bpm_far, label="FarSense-style waveform BPM", color="#3b82f6", linewidth=1.0)
    axes[2].plot(start_secs[: len(bpm_lstm)], bpm_lstm, label="CNN+LSTM waveform BPM", color="#16a34a", linewidth=1.0)
    axes[2].set_title("BPM estimated from reconstructed waveforms")
    axes[2].set_xlabel("Window start time (s)")
    axes[2].set_ylabel("Breaths per minute")
    axes[2].grid(True, linestyle="--", alpha=0.25)
    axes[2].legend(loc="upper right")

    fig.tight_layout()
    fig_path = output_dir / "session_0025_waveform_comparison.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    return fig_path


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    runs_dir = Path(args.runs_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    wave_summary_path = runs_dir / "waveform_cnn_lstm" / "summary.json"
    wave_predictions_path = runs_dir / "waveform_cnn_lstm" / "test_wave_predictions.npz"
    if not wave_summary_path.exists() or not wave_predictions_path.exists():
        raise FileNotFoundError("Waveform CNN+LSTM outputs are missing. Train the model first.")

    wave_summary = json.loads(wave_summary_path.read_text(encoding="utf-8"))
    wave_preds = np.load(wave_predictions_path, allow_pickle=False)
    y_true_model = np.asarray(wave_preds["y_true"], dtype=np.float32)
    y_pred_model = np.asarray(wave_preds["y_pred"], dtype=np.float32)

    y_true_far, y_pred_far, start_secs = build_farsense_wave_predictions(dataset_dir, args.test_capture)
    usable = min(len(y_true_model), len(y_true_far))
    y_true = y_true_model[:usable]
    y_pred_lstm_raw = y_pred_model[:usable]
    y_pred_far_raw = y_pred_far[:usable]
    start_secs = start_secs[:usable]

    y_pred_far, far_flip_ratio = align_waveform_sign(y_true, y_pred_far_raw)
    y_pred_lstm, lstm_flip_ratio = align_waveform_sign(y_true, y_pred_lstm_raw)

    far_metrics = waveform_metrics(y_true, y_pred_far)
    lstm_metrics = waveform_metrics(y_true, y_pred_lstm)

    bpm_true = estimate_bpm_from_waveform_batch(y_true)
    bpm_far = estimate_bpm_from_waveform_batch(y_pred_far)
    bpm_lstm = estimate_bpm_from_waveform_batch(y_pred_lstm)
    far_bpm_mae = float(np.nanmean(np.abs(bpm_far - bpm_true)))
    lstm_bpm_mae = float(np.nanmean(np.abs(bpm_lstm - bpm_true)))

    fig_path = save_preview_figure(output_dir, start_secs, y_true, y_pred_far, y_pred_lstm)
    pred_path = output_dir / "waveform_comparison_predictions.npz"
    np.savez_compressed(
        pred_path,
        y_true=y_true,
        y_pred_farsense=y_pred_far,
        y_pred_cnn_lstm=y_pred_lstm,
        start_secs=start_secs,
        bpm_true=bpm_true,
        bpm_farsense=bpm_far,
        bpm_cnn_lstm=bpm_lstm,
    )

    report = {
        "test_capture": args.test_capture,
        "waveform_cnn_lstm_summary": wave_summary,
        "farsense_waveform_metrics": far_metrics,
        "cnn_lstm_waveform_metrics": lstm_metrics,
        "bpm_from_waveform": {
            "farsense_mae": far_bpm_mae,
            "cnn_lstm_mae": lstm_bpm_mae,
        },
        "sign_alignment": {
            "farsense_flip_ratio": far_flip_ratio,
            "cnn_lstm_flip_ratio": lstm_flip_ratio,
        },
        "figure_file": str(fig_path),
        "predictions_file": str(pred_path),
    }
    report_path = output_dir / "summary.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"summary={report_path}")


if __name__ == "__main__":
    main()
