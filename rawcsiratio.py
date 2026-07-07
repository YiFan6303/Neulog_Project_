#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot raw CSI ratio amplitude on the selected best subcarrier.

The script:
- reads raw Intel CSI captures from `captures/*.npz`
- computes CSI ratios between RX antenna pairs under the same TX antenna
- selects the best (tx, rx_a, rx_b, subcarrier) combination using a FarSense-style
  periodicity score
- plots the full-duration raw ratio amplitude for that best subcarrier

Examples:
    python rawcsiratio.py
    python rawcsiratio.py --input captures\session_001.npz --show
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter


ROOT = Path(__file__).resolve().parent
DEFAULT_CAPTURE_DIR = ROOT / "captures"
DEFAULT_OUTPUT_DIR = ROOT / "capture_visualizations"
TARGET_FS = 100.0
SG_WINDOW = 51
SG_POLY = 3
N_PROJ = 100
FFT_NFFT = 8192
BREATH_MIN_HZ = 10.0 / 60.0
BREATH_MAX_HZ = 37.0 / 60.0
BNR_THRESH = 0.7


def ensure_imports() -> None:
    venv_site = ROOT / ".venv_serial" / "Lib" / "site-packages"
    if venv_site.exists():
        sys.path = [str(venv_site)] + [p for p in sys.path if ".offline_runtime" not in p]


ensure_imports()

import csiread  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot raw CSI ratio amplitude on the selected best subcarrier.")
    parser.add_argument(
        "--input",
        nargs="*",
        default=[],
        help="One or more .npz capture files. Default: latest file in captures/.",
    )
    parser.add_argument(
        "--max-packets",
        type=int,
        default=None,
        help="Maximum number of valid CSI packets to decode per file. Default: all packets.",
    )
    parser.add_argument(
        "--save-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directory for exported figures. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show the figure interactively after saving.",
    )
    return parser.parse_args()


def resolve_inputs(raw_inputs: list[str]) -> list[Path]:
    if raw_inputs:
        paths = [Path(item).resolve() for item in raw_inputs]
    else:
        paths = sorted(DEFAULT_CAPTURE_DIR.glob("*.npz"))
        if paths:
            paths = [paths[-1]]

    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing input files:\n" + "\n".join(missing))
    if not paths:
        raise FileNotFoundError(f"No .npz files found in {DEFAULT_CAPTURE_DIR}")
    return paths


def decode_capture(path: Path, max_packets: int | None = None) -> dict[str, object]:
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))

    packet_blob = data["packet_blob"].tobytes()
    packet_offsets = data["packet_offsets"]
    packet_lengths = data["packet_lengths"]
    packet_ts = data["packet_ts"]

    parser = csiread.Intel(None, 3, 3)

    csi_frames = []
    valid_ts = []
    skipped_packets = 0

    for idx in range(len(packet_offsets)):
        offset = int(packet_offsets[idx])
        length = int(packet_lengths[idx])
        payload = packet_blob[offset : offset + length]

        if parser.pmsg(payload) != 0xBB:
            skipped_packets += 1
            continue

        csi_frames.append(parser.get_scaled_csi()[0].copy())
        valid_ts.append(float(packet_ts[idx]))

        if max_packets is not None and len(csi_frames) >= max_packets:
            break

    if not csi_frames:
        raise ValueError(f"No valid Intel CSI packets could be decoded from {path}")

    csi = np.asarray(csi_frames)
    ts = np.asarray(valid_ts, dtype=float)
    rel_time = ts - ts[0]
    duration_sec = float(rel_time[-1]) if len(rel_time) > 1 else 0.0
    packet_rate_hz = (
        float((len(rel_time) - 1) / duration_sec)
        if duration_sec > 0 and len(rel_time) > 1
        else float("nan")
    )

    return {
        "path": path,
        "meta": meta,
        "csi": csi,
        "packet_ts": ts,
        "rel_time": rel_time,
        "skipped_packets": skipped_packets,
        "duration_sec": duration_sec,
        "packet_rate_hz": packet_rate_hz,
    }


def sg_smooth_complex(z: np.ndarray, win: int = SG_WINDOW, poly: int = SG_POLY) -> np.ndarray:
    if len(z) < win:
        return z.copy()
    return savgol_filter(np.real(z), win, poly) + 1j * savgol_filter(np.imag(z), win, poly)


def project_iq(z: np.ndarray, theta: float) -> np.ndarray:
    return np.real(z) * np.cos(theta) + np.imag(z) * np.sin(theta)


def compute_bnr(proj: np.ndarray) -> float:
    centered = proj - np.mean(proj)
    fft_mag = np.abs(np.fft.rfft(centered, n=FFT_NFFT))
    freqs = np.fft.rfftfreq(FFT_NFFT, d=1.0 / TARGET_FS)
    total_energy = np.sum(fft_mag ** 2)
    if total_energy < 1e-12:
        return 0.0
    band_mask = (freqs >= BREATH_MIN_HZ) & (freqs <= BREATH_MAX_HZ)
    if not np.any(band_mask):
        return 0.0
    peak_energy = float(np.max(fft_mag[band_mask])) ** 2
    return peak_energy / total_energy


def best_projection_bnr(z: np.ndarray) -> float:
    best_bnr = -1.0
    for k in range(N_PROJ):
        theta = k * np.pi / (N_PROJ / 2.0)
        bnr = compute_bnr(project_iq(z, theta))
        if bnr > best_bnr:
            best_bnr = bnr
    return best_bnr


def resample_complex_series(ts_seconds: np.ndarray, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rel_ts = np.asarray(ts_seconds, dtype=float) - float(ts_seconds[0])
    keep = np.ones(len(rel_ts), dtype=bool)
    keep[1:] = np.diff(rel_ts) > 1e-6
    rel_ts = rel_ts[keep]
    data = np.asarray(data, dtype=np.complex128)[keep]

    duration = rel_ts[-1]
    target_ts = np.arange(0.0, duration, 1.0 / TARGET_FS, dtype=float)
    if len(target_ts) < 10:
        raise ValueError("Not enough valid samples after resampling.")

    out = np.zeros((len(target_ts), data.shape[1]), dtype=np.complex128)
    for sc in range(data.shape[1]):
        out[:, sc] = (
            np.interp(target_ts, rel_ts, np.real(data[:, sc]))
            + 1j * np.interp(target_ts, rel_ts, np.imag(data[:, sc]))
        )
    return target_ts, out


def extract_chain_ratio_series(csi: np.ndarray, chain: tuple[int, int, int]) -> np.ndarray:
    tx, rx_a, rx_b = chain
    numerator = csi[:, :, rx_a, tx]
    denominator = csi[:, :, rx_b, tx]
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


def select_best_ratio(decoded: dict[str, object]) -> dict[str, object]:
    csi = decoded["csi"]
    ts = decoded["packet_ts"]
    _, _, n_rx, n_tx = csi.shape

    chains = [(tx, rx_a, rx_b) for tx in range(n_tx) for rx_a, rx_b in combinations(range(n_rx), 2)]
    best_result = None

    for chain in chains:
        ratio_series = extract_chain_ratio_series(csi, chain)
        _, resampled = resample_complex_series(ts, ratio_series)

        bnrs = np.zeros(resampled.shape[1], dtype=float)
        for sc in range(resampled.shape[1]):
            bnrs[sc] = best_projection_bnr(sg_smooth_complex(resampled[:, sc]))

        best_sc = int(np.argmax(bnrs))
        best_bnr = float(bnrs[best_sc])
        if best_result is None or best_bnr > best_result["best_bnr"]:
            best_result = {
                "chain": chain,
                "best_subcarrier": best_sc,
                "best_bnr": best_bnr,
                "bnrs": bnrs,
            }

    if best_result is None:
        raise RuntimeError("Could not select a best CSI ratio channel.")

    best_chain = best_result["chain"]
    ratio_full = extract_chain_ratio_series(csi, best_chain)
    resampled_time, ratio_full_resampled = resample_complex_series(ts, ratio_full)
    ratio_amp = np.abs(ratio_full_resampled[:, best_result["best_subcarrier"]])

    return {
        "chain": best_chain,
        "best_subcarrier": best_result["best_subcarrier"],
        "best_bnr": best_result["best_bnr"],
        "ratio_amplitude": ratio_amp,
        "ratio_time_axis": resampled_time,
        "bnrs": best_result["bnrs"],
    }


def plot_ratio(decoded: dict[str, object], selected: dict[str, object], save_dir: Path, show: bool) -> Path:
    path = decoded["path"]
    duration_sec = decoded["duration_sec"]
    packet_rate_hz = decoded["packet_rate_hz"]
    skipped_packets = decoded["skipped_packets"]
    meta = decoded["meta"]

    tx, rx_a, rx_b = selected["chain"]
    best_sc = selected["best_subcarrier"]
    ratio_amplitude = selected["ratio_amplitude"]
    ratio_time_axis = selected["ratio_time_axis"]

    fig, ax = plt.subplots(1, 1, figsize=(18, 7), constrained_layout=True)
    ax.plot(ratio_time_axis, ratio_amplitude, color="tab:blue", linewidth=0.9)
    ax.set_title(
        f"Raw CSI ratio amplitude on selected best subcarrier | "
        f"TX{tx + 1} | RX{rx_a + 1}/RX{rx_b + 1} | subcarrier {best_sc}"
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Ratio amplitude")
    ax.grid(alpha=0.25)

    fig.suptitle(
        f"{path.name} | packets={len(decoded['packet_ts'])} | duration={duration_sec:.2f}s | "
        f"plot_samples={len(ratio_amplitude)} @ {TARGET_FS:.1f}Hz | "
        f"rate~={packet_rate_hz:.1f}Hz | best_bnr={selected['best_bnr']:.6f} | "
        f"skipped={skipped_packets} | format={meta.get('format', 'unknown')}",
        fontsize=12,
    )

    save_dir.mkdir(parents=True, exist_ok=True)
    output_path = save_dir / f"{path.stem}_rawcsiratio.png"
    fig.savefig(output_path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return output_path


def main() -> None:
    args = parse_args()
    save_dir = Path(args.save_dir).resolve()
    inputs = resolve_inputs(args.input)

    for capture_path in inputs:
        max_packets = None if args.max_packets is None else max(1, args.max_packets)
        decoded = decode_capture(capture_path, max_packets=max_packets)
        selected = select_best_ratio(decoded)
        output_path = plot_ratio(decoded, selected, save_dir=save_dir, show=args.show)
        tx, rx_a, rx_b = selected["chain"]
        print(
            f"[OK] {capture_path.name} -> {output_path.name} | "
            f"best_chain=TX{tx + 1}:RX{rx_a + 1}/RX{rx_b + 1} | "
            f"best_subcarrier={selected['best_subcarrier']} | "
            f"best_bnr={selected['best_bnr']:.6f}"
        )


if __name__ == "__main__":
    main()
