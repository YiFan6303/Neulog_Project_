from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
from scipy.signal import find_peaks, savgol_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
CAPTURE_DIR = ROOT / "captures"
OUTPUT_DIR = ROOT / "processing_results"

# Edit only this filename to switch data.
SELECTED_CAPTURE = "session_0026.npz"


def ensure_csiread_importable() -> None:
    venv_site = ROOT / ".venv_serial" / "Lib" / "site-packages"
    if venv_site.exists():
        sys.path = [str(venv_site)] + [p for p in sys.path if ".offline_runtime" not in p]


ensure_csiread_importable()

import csiread  # noqa: E402


TARGET_FS = 100.0
WINDOW_SECONDS = 12.0
WINDOW_LEN = int(TARGET_FS * WINDOW_SECONDS)
WINDOW_STEP_SECONDS = 1.0
WINDOW_STEP = int(TARGET_FS * WINDOW_STEP_SECONDS)

SG_WINDOW = 51
SG_POLY = 3
N_PROJ = 100
FFT_NFFT = 8192
BREATH_MIN_HZ = 10.0 / 60.0
BREATH_MAX_HZ = 37.0 / 60.0
BNR_THRESH = 0.7

N_TX = 3
N_RX = 3
N_SUBCARRIERS = 30
CHAIN_CANDIDATES = [
    (tx, rx_a, rx_b)
    for tx in range(N_TX)
    for rx_a, rx_b in combinations(range(N_RX), 2)
]


def normalize_for_plot(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=float)
    if arr.size == 0:
        return arr
    valid = ~np.isnan(arr)
    if np.sum(valid) < 5:
        return arr
    lo = np.min(arr[valid])
    hi = np.max(arr[valid])
    if hi - lo < 1e-12:
        out = arr.copy()
        out[valid] = 0.0
        return out
    out = arr.copy()
    out[valid] = 2.0 * (out[valid] - lo) / (hi - lo) - 1.0
    return out


def sg_smooth_complex(z: np.ndarray, win: int = SG_WINDOW, poly: int = SG_POLY) -> np.ndarray:
    if len(z) < win:
        return z.copy()
    return savgol_filter(np.real(z), win, poly) + 1j * savgol_filter(np.imag(z), win, poly)


def project_iq(z: np.ndarray, theta: float) -> np.ndarray:
    return np.real(z) * np.cos(theta) + np.imag(z) * np.sin(theta)


def compute_bnr(proj: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    centered = proj - np.mean(proj)
    fft_mag = np.abs(np.fft.rfft(centered, n=FFT_NFFT))
    freqs = np.fft.rfftfreq(FFT_NFFT, d=1.0 / TARGET_FS)
    total_energy = np.sum(fft_mag ** 2)
    if total_energy < 1e-12:
        return 0.0, freqs, fft_mag

    band_mask = (freqs >= BREATH_MIN_HZ) & (freqs <= BREATH_MAX_HZ)
    if not np.any(band_mask):
        return 0.0, freqs, fft_mag

    peak_energy = float(np.max(fft_mag[band_mask])) ** 2
    return peak_energy / total_energy, freqs, fft_mag


def best_projection(z: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    best_bnr = -1.0
    best_theta = 0.0
    best_proj = np.zeros(len(z), dtype=float)
    best_freqs = np.array([], dtype=float)
    best_fft = np.array([], dtype=float)

    for k in range(N_PROJ):
        theta = k * np.pi / (N_PROJ / 2.0)
        proj = project_iq(z, theta)
        bnr, freqs, fft_mag = compute_bnr(proj)
        if bnr > best_bnr:
            best_bnr = bnr
            best_theta = theta
            best_proj = proj
            best_freqs = freqs
            best_fft = fft_mag

    return best_proj, best_theta, best_bnr, best_freqs, best_fft


def normalized_autocorr(y: np.ndarray) -> np.ndarray:
    centered = y - np.mean(y)
    denom = np.sum(centered ** 2)
    if denom < 1e-12:
        return np.zeros(len(y), dtype=float)
    ac = np.correlate(centered, centered, mode="full")
    ac = ac[len(y) - 1 :]
    return ac / denom


def first_peak_from_autocorr(ac: np.ndarray) -> int | None:
    min_lag = max(2, int(TARGET_FS * 60.0 / 37.0))
    max_lag = min(len(ac) - 1, int(TARGET_FS * 60.0 / 10.0))
    if min_lag >= max_lag:
        return None
    search = ac[min_lag : max_lag + 1]
    peaks, _ = find_peaks(search)
    if len(peaks) > 0:
        return min_lag + int(peaks[0])
    return min_lag + int(np.argmax(search))


def print_progress(message: str) -> None:
    print(message, flush=True)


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


def evaluate_window(window_data: np.ndarray) -> dict | None:
    projections = []
    thetas = []
    bnrs = []
    fft_list = []

    for sc in range(window_data.shape[1]):
        smooth_ratio = sg_smooth_complex(window_data[:, sc])
        proj, theta, bnr, freqs, fft_mag = best_projection(smooth_ratio)
        projections.append(proj)
        thetas.append(theta)
        bnrs.append(bnr)
        fft_list.append((freqs, fft_mag))

    bnrs = np.asarray(bnrs, dtype=float)
    max_bnr = float(np.max(bnrs))
    if max_bnr < 1e-10:
        return None

    good_idx = np.where(bnrs >= BNR_THRESH * max_bnr)[0]
    if len(good_idx) == 0:
        return None

    combined_ac = np.zeros(window_data.shape[0], dtype=float)
    for sc_idx in good_idx:
        combined_ac += bnrs[sc_idx] * normalized_autocorr(projections[sc_idx])

    peak_lag = first_peak_from_autocorr(combined_ac)
    if peak_lag is None or peak_lag <= 0:
        return None

    bpm = 60.0 * TARGET_FS / peak_lag
    best_sc = int(good_idx[np.argmax(bnrs[good_idx])])
    quality = float(combined_ac[peak_lag]) * float(np.sum(bnrs[good_idx]))
    best_freqs, best_fft = fft_list[best_sc]

    return {
        "bpm": bpm,
        "quality": quality,
        "combined_ac": combined_ac,
        "peak_lag": peak_lag,
        "good_idx": good_idx,
        "best_subcarrier": best_sc,
        "best_theta": float(thetas[best_sc]),
        "bnrs": bnrs,
        "fft_freqs": best_freqs,
        "fft_mags": best_fft,
    }


def analyze_chain(ts_seconds: np.ndarray, scaled_csi: np.ndarray, chain: tuple[int, int, int]) -> dict | None:
    ratio_series = extract_chain_ratio_series(scaled_csi, chain)
    time_axis = np.asarray(ts_seconds, dtype=float) - float(ts_seconds[0])
    resampled = ratio_series
    if len(time_axis) < WINDOW_LEN:
        return None

    best_window_result = None
    best_start = 0
    for start in range(0, len(time_axis) - WINDOW_LEN + 1, WINDOW_STEP):
        end = start + WINDOW_LEN
        window_result = evaluate_window(resampled[start:end])
        if window_result is None:
            continue
        if best_window_result is None or window_result["quality"] > best_window_result["quality"]:
            best_window_result = window_result
            best_start = start

    if best_window_result is None:
        return None

    best_end = best_start + WINDOW_LEN
    return {
        "chain": chain,
        "time_axis_full": time_axis,
        "ratio_resampled_full": resampled,
        "window_start_idx": best_start,
        "window_end_idx": best_end,
        "window_start_sec": float(time_axis[best_start]),
        "window_end_sec": float(time_axis[best_end - 1]),
        "window_result": best_window_result,
    }


def decode_capture(path: Path) -> dict[str, object]:
    print_progress(f"[1/4] Decoding capture: {path.name}")
    data = np.load(path, allow_pickle=False)
    packet_blob = data["packet_blob"].tobytes()
    packet_offsets = data["packet_offsets"]
    packet_lengths = data["packet_lengths"]
    packet_ts = data["packet_ts"]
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

    raw_packet_ts = np.asarray(valid_ts, dtype=float)
    raw_scaled_csi = np.asarray(scaled_frames, dtype=np.complex128)
    print_progress(f"      Valid CSI packets: {len(raw_packet_ts)}")
    downsampled_ts, downsampled_csi = downsample_frames_to_100hz(raw_packet_ts, raw_scaled_csi, TARGET_FS)
    print_progress(f"      Downsampled to {len(downsampled_ts)} frames at {TARGET_FS:.0f} Hz")

    return {
        "path": path,
        "meta": meta,
        "packet_ts_raw": raw_packet_ts,
        "scaled_csi_raw": raw_scaled_csi,
        "packet_ts": downsampled_ts,
        "scaled_csi": downsampled_csi,
        "gt_resp": gt_resp,
        "gt_ts": gt_ts,
    }


def projection_debug_for_best_window(result: dict) -> dict:
    best_sc = result["window_result"]["best_subcarrier"]
    best_window = result["best_window"]
    smooth_ratio = sg_smooth_complex(best_window[:, best_sc])

    theta_grid = np.array([k * np.pi / (N_PROJ / 2.0) for k in range(N_PROJ)], dtype=float)
    bnr_curve = np.zeros(N_PROJ, dtype=float)
    var_curve = np.zeros(N_PROJ, dtype=float)
    best_periodic_proj = None
    best_periodic_theta = 0.0
    best_periodic_bnr = -1.0
    best_var_proj = None
    best_var_theta = 0.0
    best_var_value = -1.0

    for idx, theta in enumerate(theta_grid):
        proj = project_iq(smooth_ratio, theta)
        bnr, _, _ = compute_bnr(proj)
        variance = float(np.var(proj))
        bnr_curve[idx] = bnr
        var_curve[idx] = variance
        if bnr > best_periodic_bnr:
            best_periodic_bnr = bnr
            best_periodic_theta = float(theta)
            best_periodic_proj = proj
        if variance > best_var_value:
            best_var_value = variance
            best_var_theta = float(theta)
            best_var_proj = proj

    return {
        "window_time_axis": np.arange(best_window.shape[0], dtype=float) / TARGET_FS,
        "complex_ratio_window": smooth_ratio,
        "amplitude": np.abs(smooth_ratio),
        "phase": np.unwrap(np.angle(smooth_ratio)),
        "best_periodic_projection": best_periodic_proj,
        "best_periodic_theta": best_periodic_theta,
        "best_variance_projection": best_var_proj,
        "best_variance_theta": best_var_theta,
        "theta_grid": theta_grid,
        "bnr_curve": bnr_curve,
        "var_curve": var_curve,
    }


def analyze_capture(capture_path: Path) -> dict:
    decoded = decode_capture(capture_path)
    ts_seconds = decoded["packet_ts"]
    scaled_csi = decoded["scaled_csi"]
    raw_packet_ts = decoded["packet_ts_raw"]

    print_progress("[2/4] Searching best antenna pair and subcarrier combination")
    best_chain_result = None
    for chain_idx, chain in enumerate(CHAIN_CANDIDATES, start=1):
        print_progress(f"      Chain {chain_idx}/{len(CHAIN_CANDIDATES)}: {chain}")
        chain_result = analyze_chain(ts_seconds, scaled_csi, chain)
        if chain_result is None:
            continue
        if (
            best_chain_result is None
            or chain_result["window_result"]["quality"] > best_chain_result["window_result"]["quality"]
        ):
            best_chain_result = chain_result

    if best_chain_result is None:
        raise RuntimeError(f"Could not derive a valid FarSense waveform from {capture_path.name}")

    best_chain = best_chain_result["chain"]
    best_sc = best_chain_result["window_result"]["best_subcarrier"]
    best_theta = best_chain_result["window_result"]["best_theta"]
    full_ratio = best_chain_result["ratio_resampled_full"][:, best_sc]
    full_smoothed = sg_smooth_complex(full_ratio)
    full_raw_proj = project_iq(full_ratio, best_theta)
    full_filt_proj = project_iq(full_smoothed, best_theta)
    tx, rx_a, rx_b = best_chain
    raw_csi_a = np.abs(scaled_csi[:, best_sc, rx_a, tx])
    raw_csi_b = np.abs(scaled_csi[:, best_sc, rx_b, tx])

    gt_resp = np.asarray(decoded["gt_resp"], dtype=float)
    gt_ts = np.asarray(decoded["gt_ts"], dtype=float)
    gt_time_axis = np.array([], dtype=float)
    gt_resp_resampled = np.array([], dtype=float)
    if len(gt_ts) > 1 and len(gt_resp) > 1:
        gt_time_axis, gt_resp_resampled = resample_real_series(gt_ts, gt_resp, target_fs=TARGET_FS)

    packet_ts = np.asarray(ts_seconds, dtype=float)
    duration_seconds = float(packet_ts[-1] - packet_ts[0]) if len(packet_ts) > 1 else 0.0
    raw_valid_deltas = np.diff(np.asarray(raw_packet_ts, dtype=float))
    raw_valid_deltas = raw_valid_deltas[raw_valid_deltas > 1e-6]
    input_rate_hz = float(1.0 / np.median(raw_valid_deltas)) if len(raw_valid_deltas) > 0 else float("nan")
    valid_deltas = np.diff(packet_ts)
    valid_deltas = valid_deltas[valid_deltas > 1e-6]
    downsampled_rate_hz = float(1.0 / np.median(valid_deltas)) if len(valid_deltas) > 0 else float("nan")

    result = {
        "capture_path": capture_path,
        "meta": decoded["meta"],
        "gt_resp": gt_resp,
        "gt_ts": gt_ts,
        "gt_time_resampled": gt_time_axis,
        "gt_resp_resampled": gt_resp_resampled,
        "frame_count": int(len(packet_ts)),
        "raw_frame_count": int(len(raw_packet_ts)),
        "duration_seconds": duration_seconds,
        "input_rate_hz": input_rate_hz,
        "downsampled_rate_hz": downsampled_rate_hz,
        "chain": best_chain,
        "time_axis_full": best_chain_result["time_axis_full"],
        "window_start_sec": best_chain_result["window_start_sec"],
        "window_end_sec": best_chain_result["window_end_sec"],
        "best_window": best_chain_result["ratio_resampled_full"][
            best_chain_result["window_start_idx"] : best_chain_result["window_end_idx"]
        ],
        "window_result": best_chain_result["window_result"],
        "best_subcarrier_full_raw_csi_a": raw_csi_a,
        "best_subcarrier_full_raw_csi_b": raw_csi_b,
        "best_subcarrier_full_raw_projection": full_raw_proj,
        "best_subcarrier_full_filtered_projection": full_filt_proj,
        "best_subcarrier_full_ratio": full_ratio,
    }
    result["debug"] = projection_debug_for_best_window(result)
    return result


def save_outputs(result: dict) -> tuple[Path, Path]:
    print_progress("[3/4] Saving figure and summary")
    capture_name = result["capture_path"].stem
    output_dir = OUTPUT_DIR / capture_name
    output_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16, 20), constrained_layout=True)
    gs = fig.add_gridspec(5, 2, height_ratios=[1.0, 1.0, 1.0, 1.0, 1.0])

    ax_csi = fig.add_subplot(gs[0, :])
    ax_raw = fig.add_subplot(gs[1, :])
    ax_filtered = fig.add_subplot(gs[2, :])
    ax_complex = fig.add_subplot(gs[3, 0])
    ax_bnr = fig.add_subplot(gs[3, 1])
    ax_autocorr = fig.add_subplot(gs[4, 0])
    ax_spectrum = fig.add_subplot(gs[4, 1])

    time_axis = result["time_axis_full"]
    raw_csi_a = normalize_for_plot(result["best_subcarrier_full_raw_csi_a"])
    raw_csi_b = normalize_for_plot(result["best_subcarrier_full_raw_csi_b"])
    raw_proj = normalize_for_plot(result["best_subcarrier_full_raw_projection"])
    filt_proj = normalize_for_plot(result["best_subcarrier_full_filtered_projection"])

    tx, rx_a, rx_b = result["chain"]
    best_sc = result["window_result"]["best_subcarrier"]
    ax_csi.plot(time_axis, raw_csi_a, color="#1f77b4", linewidth=0.9, label=f"CSI amplitude RX{rx_a}/TX{tx}")
    ax_csi.plot(time_axis, raw_csi_b, color="#ff7f0e", linewidth=0.9, label=f"CSI amplitude RX{rx_b}/TX{tx}")
    ax_csi.axvspan(result["window_start_sec"], result["window_end_sec"], color="#f4d03f", alpha=0.18)
    ax_csi.set_title(f"Raw CSI amplitude on selected subcarrier {best_sc}")
    ax_csi.set_xlabel("Time (s)")
    ax_csi.set_ylabel("Normalized amplitude")
    ax_csi.grid(True, linestyle="--", alpha=0.3)
    ax_csi.legend(loc="upper right")

    ax_raw.plot(time_axis, raw_proj, color="#4c78a8", linewidth=0.9)
    ax_raw.axvspan(result["window_start_sec"], result["window_end_sec"], color="#f4d03f", alpha=0.18)
    ax_raw.set_title("Row 1: raw CSI-ratio projection on the best axis")
    ax_raw.set_xlabel("Time (s)")
    ax_raw.set_ylabel("Normalized amplitude")
    ax_raw.grid(True, linestyle="--", alpha=0.3)

    ax_filtered.plot(time_axis, filt_proj, color="#e67e22", linewidth=1.3, label="FarSense filtered waveform")
    if len(result["gt_time_resampled"]) > 0:
        gt_show = normalize_for_plot(result["gt_resp_resampled"])
        max_t = min(len(gt_show), len(result["gt_time_resampled"]))
        ax_filtered.plot(
            result["gt_time_resampled"][:max_t],
            gt_show[:max_t],
            color="#27ae60",
            linewidth=1.1,
            alpha=0.9,
            label="GT respiration",
        )
    ax_filtered.axvspan(result["window_start_sec"], result["window_end_sec"], color="#f4d03f", alpha=0.18)
    ax_filtered.set_title("Row 2: FarSense filtered respiration waveform with GT")
    ax_filtered.set_xlabel("Time (s)")
    ax_filtered.set_ylabel("Normalized amplitude")
    ax_filtered.grid(True, linestyle="--", alpha=0.3)
    ax_filtered.legend(loc="upper right")

    debug = result["debug"]
    z = debug["complex_ratio_window"]
    ax_complex.plot(np.real(z), np.imag(z), color="#6c5ce7", linewidth=1.0)
    ax_complex.scatter(np.real(z), np.imag(z), c=np.linspace(0, 1, len(z)), cmap="plasma", s=10)
    ax_complex.set_title("Row 3a: Fig. 14(a)-style CSI ratio in complex plane")
    ax_complex.set_xlabel("I")
    ax_complex.set_ylabel("Q")
    ax_complex.grid(True, linestyle="--", alpha=0.3)
    ax_complex.axis("equal")

    bnrs = result["window_result"]["bnrs"]
    good_idx = set(int(i) for i in result["window_result"]["good_idx"])
    colors = ["#f28e2b" if idx in good_idx else "#c7c7c7" for idx in range(len(bnrs))]
    ax_bnr.bar(np.arange(len(bnrs)), bnrs, color=colors, edgecolor="black", linewidth=0.35)
    ax_bnr.axhline(BNR_THRESH * np.max(bnrs), color="#c0392b", linestyle="--", linewidth=1.0)
    ax_bnr.set_title("Row 3b: subcarrier BNR and selected good subcarriers")
    ax_bnr.set_xlabel("Subcarrier index")
    ax_bnr.set_ylabel("BNR")
    ax_bnr.grid(True, axis="y", linestyle="--", alpha=0.3)

    combined_ac = result["window_result"]["combined_ac"]
    lag_t = np.arange(len(combined_ac), dtype=float) / TARGET_FS
    peak_lag = result["window_result"]["peak_lag"]
    ax_autocorr.plot(lag_t, combined_ac, color="#2ca02c", linewidth=1.2)
    ax_autocorr.axvline(peak_lag / TARGET_FS, color="#c0392b", linestyle="--", linewidth=1.0)
    ax_autocorr.set_title(
        f"Row 4a: weighted autocorrelation | first peak={peak_lag / TARGET_FS:.2f}s"
    )
    ax_autocorr.set_xlabel("Lag (s)")
    ax_autocorr.set_ylabel("Correlation")
    ax_autocorr.grid(True, linestyle="--", alpha=0.3)

    fft_freqs = result["window_result"]["fft_freqs"]
    fft_mags = result["window_result"]["fft_mags"]
    band_mask = (fft_freqs >= 0.0) & (fft_freqs <= 1.0)
    fft_show = fft_mags[band_mask]
    if np.max(fft_show) > 0:
        fft_show = fft_show / np.max(fft_show)
    ax_spectrum.plot(fft_freqs[band_mask], fft_show, color="#d62728", linewidth=1.2)
    ax_spectrum.axvspan(BREATH_MIN_HZ, BREATH_MAX_HZ, color="#f9e79f", alpha=0.25)
    ax_spectrum.set_title(
        f"Row 4b: 12 s zero-padded spectrum | estimated rate={result['window_result']['bpm']:.2f} bpm"
    )
    ax_spectrum.set_xlabel("Frequency (Hz)")
    ax_spectrum.set_ylabel("Normalized magnitude")
    ax_spectrum.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(
        (
            f"{result['capture_path'].name} | FarSense reproduction on saved npz capture | "
            f"best chain={result['chain']} | best subcarrier={result['window_result']['best_subcarrier']}"
        ),
        fontsize=14,
    )

    figure_path = output_dir / "farsense_reproduction_overview.png"
    fig.savefig(figure_path, dpi=220)
    plt.close(fig)

    summary = {
        "capture_file": result["capture_path"].name,
        "raw_frames_before_downsample": result["raw_frame_count"],
        "frames": result["frame_count"],
        "duration_seconds": round(result["duration_seconds"], 6),
        "input_rate_hz_before_resample": round(result["input_rate_hz"], 6),
        "downsampled_rate_hz": round(result["downsampled_rate_hz"], 6),
        "analysis_rate_hz": TARGET_FS,
        "window_seconds": WINDOW_SECONDS,
        "projection_candidates": N_PROJ,
        "fft_nfft": FFT_NFFT,
        "breath_band_bpm": [10, 37],
        "bnr_threshold_ratio": BNR_THRESH,
        "best_chain": list(result["chain"]),
        "best_subcarrier": int(result["window_result"]["best_subcarrier"]),
        "best_theta_pi": result["window_result"]["best_theta"] / np.pi,
        "best_window_start_sec": round(result["window_start_sec"], 6),
        "best_window_end_sec": round(result["window_end_sec"], 6),
        "estimated_bpm": round(result["window_result"]["bpm"], 6),
        "good_subcarriers": [int(v) for v in result["window_result"]["good_idx"]],
    }
    summary_path = output_dir / "farsense_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return figure_path, summary_path


def main() -> None:
    capture_path = (CAPTURE_DIR / SELECTED_CAPTURE).resolve()
    if not capture_path.exists():
        raise FileNotFoundError(f"Capture file not found: {capture_path}")

    print_progress(f"Running FarSense reproduction for {capture_path.name}")
    result = analyze_capture(capture_path)
    figure_path, summary_path = save_outputs(result)

    print_progress("[4/4] Done")
    print(f"capture={capture_path.name}")
    print(f"raw_frames_before_downsample={result['raw_frame_count']}")
    print(f"frames={result['frame_count']}")
    print(f"duration={result['duration_seconds']:.2f}s")
    print(f"input_rate_before_resample={result['input_rate_hz']:.2f}Hz")
    print(f"downsampled_rate={result['downsampled_rate_hz']:.2f}Hz")
    print(f"analysis_rate={TARGET_FS:.2f}Hz")
    print(f"best_chain={result['chain']}")
    print(f"best_subcarrier={result['window_result']['best_subcarrier']}")
    print(f"best_window={result['window_start_sec']:.2f}-{result['window_end_sec']:.2f}s")
    print(f"estimated_bpm={result['window_result']['bpm']:.2f}")
    print(f"figure={figure_path}")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
