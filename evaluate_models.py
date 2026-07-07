#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml_features import DEFAULT_TEST_CAPTURE


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = ROOT / "ml_dataset"
DEFAULT_RUNS_DIR = ROOT / "ml_runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize model evaluation artifacts.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    return parser.parse_args()


def load_json_if_exists(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_dataset(dataset_dir: Path) -> dict[str, object]:
    manifest = load_json_if_exists(dataset_dir / "manifest.json")
    if manifest is None:
        return {"available": False}
    return {
        "available": True,
        "test_capture": manifest.get("test_capture", DEFAULT_TEST_CAPTURE),
        "splits": manifest.get("splits", {}),
    }


def summarize_runs(runs_dir: Path) -> dict[str, object]:
    out = {}
    for model_name in ("farsense_baseline", "cnn", "cnn_lstm", "cnn_lstm_selected"):
        summary = load_json_if_exists(runs_dir / model_name / "summary.json")
        out[model_name] = summary
    return out


def extract_metrics(summary: dict | None) -> dict[str, float] | None:
    if summary is None:
        return None
    if "test_metrics" in summary:
        return summary["test_metrics"]
    if "window_metrics" in summary:
        return summary["window_metrics"]
    return None


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    runs_dir = Path(args.runs_dir).resolve()

    report = {
        "dataset": summarize_dataset(dataset_dir),
        "runs": summarize_runs(runs_dir),
    }

    report_path = runs_dir / "evaluation_report.json"
    runs_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"report={report_path}")
    if report["dataset"]["available"]:
        splits = report["dataset"]["splits"]
        for split_name in ("train", "val", "test"):
            if split_name in splits:
                print(f"{split_name}_samples={splits[split_name]['sample_count']}")
    for model_name, summary in report["runs"].items():
        if summary is None:
            print(f"{model_name}=missing")
        else:
            metrics = extract_metrics(summary) or {}
            print(f"{model_name}_test_mae={metrics.get('mae')}")
            print(f"{model_name}_test_rmse={metrics.get('rmse')}")


if __name__ == "__main__":
    main()
