#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml_features import (
    CAPTURE_DIR,
    DEFAULT_TEST_CAPTURE,
    WINDOW_SECONDS,
    build_window_samples,
    list_capture_paths,
    load_capture,
    pack_samples,
    split_capture_paths,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "ml_dataset"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build CNN/LSTM dataset from CSI captures.")
    parser.add_argument(
        "--capture-dir",
        default=str(CAPTURE_DIR),
        help=f"Capture directory. Default: {CAPTURE_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--test-capture",
        default=DEFAULT_TEST_CAPTURE,
        help=f"Fixed held-out test capture. Default: {DEFAULT_TEST_CAPTURE}",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation split ratio applied to non-test captures. Default: 0.2",
    )
    return parser.parse_args()


def save_split(output_dir: Path, split_name: str, packed: dict[str, np.ndarray]) -> Path:
    output_path = output_dir / f"{split_name}.npz"
    np.savez_compressed(output_path, **packed)
    return output_path


def main() -> None:
    args = parse_args()
    capture_dir = Path(args.capture_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    capture_paths = list_capture_paths(capture_dir)
    splits = split_capture_paths(capture_paths, test_capture_name=args.test_capture, val_ratio=args.val_ratio)

    manifest: dict[str, object] = {
        "capture_dir": str(capture_dir),
        "window_seconds": WINDOW_SECONDS,
        "test_capture": args.test_capture,
        "splits": {},
    }

    for split_name, split_paths in splits.items():
        print(f"[{split_name}] loading {len(split_paths)} capture(s)")
        samples = []
        for capture_path in split_paths:
            print(f"  - {capture_path.name}")
            capture = load_capture(capture_path)
            samples.extend(build_window_samples(capture))

        packed = pack_samples(samples)
        output_path = save_split(output_dir, split_name, packed)
        manifest["splits"][split_name] = {
            "captures": [path.name for path in split_paths],
            "sample_count": int(len(packed["y"])),
            "feature_shape": list(packed["X"].shape),
            "label_mean_bpm": float(np.mean(packed["y"])) if len(packed["y"]) else None,
            "label_std_bpm": float(np.std(packed["y"])) if len(packed["y"]) else None,
            "output_file": str(output_path),
        }
        print(f"  saved {output_path.name} with {len(packed['y'])} sample(s)")

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()

