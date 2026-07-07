#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from farsense_capture_breath import (
    TARGET_FS,
    WINDOW_LEN,
    evaluate_window,
    extract_chain_ratio_series,
)
from ml_features import DEFAULT_TEST_CAPTURE, load_capture, select_best_chain_by_band_energy


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = ROOT / "ml_dataset"
DEFAULT_OUTPUT_DIR = ROOT / "ml_runs" / "farsense_baseline"
DEFAULT_OFFLINE_RESULTS_DIR = ROOT / "offline_results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FarSense-style baseline on the fixed test capture.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--test-capture", default=DEFAULT_TEST_CAPTURE)
    parser.add_argument("--offline-results-dir", default=str(DEFAULT_OFFLINE_RESULTS_DIR))
    return parser.parse_args()


def estimate_window_bpm(window_csi: np.ndarray, chain: tuple[int, int, int]) -> tuple[float | None, float]:
    ratio = extract_chain_ratio_series(window_csi, chain)
    result = evaluate_window(ratio)
    if result is None:
        return None, 0.0
    return float(result["bpm"]), float(result["quality"])


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    offline_results_dir = Path(args.offline_results_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    test_npz = np.load(dataset_dir / "test.npz", allow_pickle=False)
    test_capture_path = ROOT / "captures" / args.test_capture
    capture = load_capture(test_capture_path)
    scaled_csi = np.asarray(capture["scaled_csi"], dtype=np.complex128)
    best_chain = tuple(int(v) for v in select_best_chain_by_band_energy(scaled_csi))

    y_true = np.asarray(test_npz["y"], dtype=np.float32)
    start_secs = np.asarray(test_npz["window_start_sec"], dtype=np.float32)

    y_pred = []
    qualities = []
    for start_sec in start_secs:
        start_idx = int(round(float(start_sec) * TARGET_FS))
        end_idx = start_idx + WINDOW_LEN
        if end_idx > len(scaled_csi):
            break
        pred_bpm, quality = estimate_window_bpm(scaled_csi[start_idx:end_idx], best_chain)
        y_pred.append(np.nan if pred_bpm is None else float(pred_bpm))
        qualities.append(float(quality))

    y_pred = np.asarray(y_pred, dtype=np.float32)
    qualities = np.asarray(qualities, dtype=np.float32)
    y_true = y_true[: len(y_pred)]

    valid = ~np.isnan(y_pred)
    valid_true = y_true[valid]
    valid_pred = y_pred[valid]
    mae = float(np.mean(np.abs(valid_pred - valid_true))) if len(valid_true) else float("nan")
    rmse = float(np.sqrt(np.mean((valid_pred - valid_true) ** 2))) if len(valid_true) else float("nan")

    summary_name = Path(args.test_capture).stem
    summary_path = offline_results_dir / summary_name / "farsense_summary.json"
    if summary_path.exists():
        existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        session_bpm = float(existing_summary["estimated_bpm"])
    else:
        session_bpm = float("nan")
    session_gt_mean = float(np.mean(y_true)) if len(y_true) else float("nan")
    session_pred_mean = float(np.nanmean(y_pred)) if len(y_pred) else float("nan")

    predictions_path = output_dir / "test_predictions.npz"
    np.savez_compressed(
        predictions_path,
        y_true=y_true,
        y_pred=y_pred,
        quality=qualities,
        window_start_sec=start_secs[: len(y_pred)],
    )

    summary = {
        "model": "farsense_baseline",
        "test_capture": args.test_capture,
        "window_metrics": {
            "valid_windows": int(np.sum(valid)),
            "total_windows": int(len(y_true)),
            "mae": mae,
            "rmse": rmse,
        },
        "session_level": {
            "best_chain": list(best_chain),
            "farsense_capture_breath_estimated_bpm": session_bpm,
            "test_window_gt_mean_bpm": session_gt_mean,
            "test_window_pred_mean_bpm": session_pred_mean,
        },
        "test_predictions_file": str(predictions_path),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"summary={summary_path}")
    print(f"window_mae={mae}")
    print(f"window_rmse={rmse}")
    print(f"session_farsense_bpm={session_bpm}")
    print(f"session_test_gt_mean_bpm={session_gt_mean}")
    print(f"session_test_pred_mean_bpm={session_pred_mean}")


if __name__ == "__main__":
    main()
