import argparse
import socket
import sys
import threading
import time
from collections import deque
from itertools import combinations
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
OFFLINE_RUNTIME = PROJECT_ROOT / ".offline_runtime"


def maybe_enable_offline_runtime():
    if not OFFLINE_RUNTIME.exists():
        return

    # The bundled runtime in this repo was prepared for CPython 3.12 only.
    if sys.version_info[:2] != (3, 12):
        return

    sys.path.insert(0, str(OFFLINE_RUNTIME))


maybe_enable_offline_runtime()

import csiread
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, savgol_filter

try:
    from neulog_reader import NeuLogReader
    NEULOG_IMPORT_ERROR = None
except Exception as exc:
    NeuLogReader = None
    NEULOG_IMPORT_ERROR = exc


# ============================================================
# Parameters
# ============================================================
CSI_PORT = 10010

TARGET_FS = 100.0
INPUT_THROTTLE_FS = TARGET_FS
MIN_EFFECTIVE_FS = 2.0
REFRESH_TIME = 12.0
WINDOW_SECONDS = 12.0
TOTAL_LEN = int(TARGET_FS * REFRESH_TIME)
WINDOW_LEN = int(TARGET_FS * WINDOW_SECONDS)
RAW_CACHE_SECONDS = 18.0
ESTIMATE_EVERY_SECONDS = 2.0

SG_WINDOW = 51
SG_POLY = 3
N_PROJ = 100
FFT_NFFT = 8192

BREATH_MIN_HZ = 10.0 / 60.0
BREATH_MAX_HZ = 37.0 / 60.0
BNR_THRESH = 0.7

ALIGN_MAX_LAG_SECONDS = 4.0
NEULOG_POLL_SECONDS = 0.05

N_TX = 3
N_RX = 3
N_SUBCARRIERS = 30

# FarSense uses one Tx and two Rx antennas. For a 3x3 NIC we keep the same
# ratio structure and select the best chain online.
CHAIN_CANDIDATES = [
    (tx, rx_a, rx_b)
    for tx in range(N_TX)
    for rx_a, rx_b in combinations(range(N_RX), 2)
]


# ============================================================
# Shared state
# ============================================================
running = True
data_lock = threading.Lock()

chain_caches = {chain: deque() for chain in CHAIN_CANDIDATES}

display_resp_pattern = [np.nan] * TOTAL_LEN
display_gt_aligned = [np.nan] * TOTAL_LEN
display_gt_raw = [np.nan] * TOTAL_LEN
csi_preview_history = deque(maxlen=2400)

resp_gt_history = deque(maxlen=2400)
latest_csi_window_history = deque(maxlen=WINDOW_LEN)
latest_gt_window_history = deque(maxlen=WINDOW_LEN)
bpm_history = deque(maxlen=5)

breathing_bpm = np.nan
gt_breathing_bpm = np.nan
best_chain_global = None
best_subcarrier_global = None
best_theta_pi_global = np.nan
good_subcarrier_count = 0
quality_score_global = 0.0
input_rate_hz_global = np.nan
effective_fs_global = np.nan
csi_packets_global = 0
csi_status_global = "INIT"
csi_source_global = "udp-live"

alignment_lag_sec_global = 0.0
alignment_corr_global = np.nan
alignment_sign_global = 1.0

fft_freqs_global = None
fft_mags_global = None


# ============================================================
# Utilities
# ============================================================
def normalize_for_plot(data):
    arr = np.asarray(data, dtype=float)
    valid = np.isfinite(arr)
    if np.sum(valid) < 5:
        return arr

    lo = float(np.min(arr[valid]))
    hi = float(np.max(arr[valid]))
    if hi - lo < 1e-9:
        return arr

    out = arr.copy()
    out[valid] = 2.0 * (out[valid] - lo) / (hi - lo) - 1.0
    return out


def linear_interp(data, target_len):
    arr = np.asarray(data, dtype=float)
    if len(arr) == 0:
        return np.full(target_len, np.nan)
    if len(arr) == 1:
        return np.full(target_len, arr[0])
    return np.interp(
        np.linspace(0, len(arr) - 1, target_len),
        np.linspace(0, len(arr) - 1, len(arr)),
        arr,
    )


def bandpass_filter(data, low_hz, high_hz, fs=TARGET_FS, order=4):
    arr = np.asarray(data, dtype=float)
    if len(arr) < max(16, order * 3):
        return arr.copy()

    nyq = 0.5 * fs
    low = max(low_hz / nyq, 1e-6)
    high = min(high_hz / nyq, 0.999)
    if low >= high:
        return arr.copy()

    b, a = butter(order, [low, high], btype="band")
    try:
        return filtfilt(b, a, arr)
    except ValueError:
        return arr.copy()


def estimate_effective_fs_from_ts(ts):
    ts = np.asarray(ts, dtype=float)
    if len(ts) < 4:
        return MIN_EFFECTIVE_FS
    diffs = np.diff(ts)
    diffs = diffs[diffs > 1e-6]
    if len(diffs) == 0:
        return MIN_EFFECTIVE_FS
    raw_fs = float(1.0 / np.median(diffs))
    return float(np.clip(raw_fs, MIN_EFFECTIVE_FS, TARGET_FS))


def preview_from_ratios(ratios_dict):
    if not ratios_dict:
        return np.nan
    per_chain = []
    for ratio in ratios_dict.values():
        ratio = np.asarray(ratio, dtype=np.complex128)
        if ratio.size == 0:
            continue
        per_chain.append(float(np.mean(np.abs(ratio))))
    if not per_chain:
        return np.nan
    return float(np.median(per_chain))


def sg_smooth_complex(z, win=SG_WINDOW, poly=SG_POLY):
    if len(z) < win:
        return z.copy()
    return savgol_filter(np.real(z), win, poly) + 1j * savgol_filter(np.imag(z), win, poly)


def project_iq(z, theta):
    return np.real(z) * np.cos(theta) + np.imag(z) * np.sin(theta)


def compute_bnr(proj, fs):
    centered = proj - np.mean(proj)
    fft_mag = np.abs(np.fft.rfft(centered, n=FFT_NFFT))
    freqs = np.fft.rfftfreq(FFT_NFFT, d=1.0 / fs)

    total_energy = float(np.sum(fft_mag ** 2))
    if total_energy < 1e-12:
        return 0.0, freqs, fft_mag

    band_mask = (freqs >= BREATH_MIN_HZ) & (freqs <= BREATH_MAX_HZ)
    if not np.any(band_mask):
        return 0.0, freqs, fft_mag

    peak_energy = float(np.max(fft_mag[band_mask])) ** 2
    return peak_energy / total_energy, freqs, fft_mag


def best_projection(z, fs):
    best_bnr = -1.0
    best_theta = 0.0
    best_proj = np.zeros(len(z), dtype=float)
    best_freqs = None
    best_fft = None

    for k in range(N_PROJ):
        theta = k * np.pi / (N_PROJ / 2.0)
        proj = project_iq(z, theta)
        bnr, freqs, fft_mag = compute_bnr(proj, fs)
        if bnr > best_bnr:
            best_bnr = bnr
            best_theta = theta
            best_proj = proj
            best_freqs = freqs
            best_fft = fft_mag

    return best_proj, best_theta, best_bnr, best_freqs, best_fft


def normalized_autocorr(y):
    centered = y - np.mean(y)
    denom = float(np.sum(centered ** 2))
    if denom < 1e-12:
        return np.zeros(len(y), dtype=float)
    ac = np.correlate(centered, centered, mode="full")
    ac = ac[len(y) - 1 :]
    return ac / denom


def first_peak_from_autocorr(ac, fs):
    min_lag = max(2, int(fs / BREATH_MAX_HZ))
    max_lag = min(len(ac) - 1, int(fs / BREATH_MIN_HZ))
    if min_lag >= max_lag:
        return None

    search = ac[min_lag : max_lag + 1]
    peaks, _ = find_peaks(search)
    if len(peaks) > 0:
        return min_lag + int(peaks[0])
    return min_lag + int(np.argmax(search))


def periodicity_score(ac, fs):
    peak_lag = first_peak_from_autocorr(ac, fs)
    if peak_lag is None or peak_lag <= 0:
        return 0.0, None
    return float(ac[peak_lag]), peak_lag


def estimate_rate_from_signal(signal_data, fs):
    arr = np.asarray(signal_data, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < max(16, int(fs * 4)):
        return np.nan, None, None

    arr = arr - np.mean(arr)
    fft_mag = np.abs(np.fft.rfft(arr * np.hanning(len(arr)), n=FFT_NFFT))
    freqs = np.fft.rfftfreq(FFT_NFFT, d=1.0 / fs)
    band = (freqs >= BREATH_MIN_HZ) & (freqs <= BREATH_MAX_HZ)
    if not np.any(band):
        return np.nan, freqs, fft_mag

    peak_idx = np.where(band)[0][np.argmax(fft_mag[band])]
    return float(freqs[peak_idx] * 60.0), freqs, fft_mag


def candidate_bind_addresses(default_host):
    candidates = []
    for host in [default_host, "0.0.0.0", socket.gethostbyname(socket.gethostname())]:
        if host and host not in candidates:
            candidates.append(host)

    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("8.8.8.8", 80))
        host = probe.getsockname()[0]
        probe.close()
        if host and host not in candidates:
            candidates.append(host)
    except OSError:
        pass

    return [host for host in candidates if host]


def extract_chain_ratios(scaled_csi):
    ratios = {}
    for tx, rx_a, rx_b in CHAIN_CANDIDATES:
        numerator = scaled_csi[:, rx_a, tx]
        denominator = scaled_csi[:, rx_b, tx]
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
        ratios[(tx, rx_a, rx_b)] = ratio
    return ratios


def prune_old_samples(buffer, now_ts, keep_seconds=RAW_CACHE_SECONDS):
    cutoff = now_ts - keep_seconds
    while buffer and buffer[0][0] < cutoff:
        buffer.popleft()


def resample_complex_window(buffer, target_fs=None, window_seconds=WINDOW_SECONDS):
    if len(buffer) < 10:
        return None, None, None

    latest_ts = buffer[-1][0]
    start_ts = latest_ts - window_seconds
    recent = [(ts, vec) for ts, vec in buffer if ts >= start_ts]
    if len(recent) < 8:
        return None, None, None

    ts = np.array([item[0] for item in recent], dtype=float)
    data = np.array([item[1] for item in recent], dtype=np.complex128)

    keep = np.ones(len(ts), dtype=bool)
    keep[1:] = np.diff(ts) > 1e-6
    ts = ts[keep]
    data = data[keep]

    if len(ts) < 8 or (ts[-1] - ts[0]) < min(window_seconds * 0.6, 4.0):
        return None, None, None

    fs = estimate_effective_fs_from_ts(ts) if target_fs is None else float(target_fs)
    window_len = max(16, int(fs * window_seconds))
    target_ts = latest_ts - (window_seconds - np.arange(window_len, dtype=float) / fs)
    out = np.zeros((len(target_ts), data.shape[1]), dtype=np.complex128)

    for sc in range(data.shape[1]):
        out[:, sc] = (
            np.interp(target_ts, ts, np.real(data[:, sc]))
            + 1j * np.interp(target_ts, ts, np.imag(data[:, sc]))
        )

    return target_ts, out, fs


def resample_scalar_window(history, target_fs, window_seconds=WINDOW_SECONDS, shift_seconds=0.0):
    if len(history) < 5:
        return None, None

    ts = np.array([item[0] + shift_seconds for item in history], dtype=float)
    vals = np.array([item[1] for item in history], dtype=float)

    latest_ts = ts[-1]
    start_ts = latest_ts - window_seconds
    keep = ts >= start_ts
    ts = ts[keep]
    vals = vals[keep]
    if len(ts) < 5:
        return None, None

    uniq = np.ones(len(ts), dtype=bool)
    uniq[1:] = np.diff(ts) > 1e-6
    ts = ts[uniq]
    vals = vals[uniq]
    if len(ts) < 5 or (ts[-1] - ts[0]) < min(window_seconds * 0.5, 4.0):
        return None, None

    window_len = max(16, int(target_fs * window_seconds))
    target_ts = latest_ts - (window_seconds - np.arange(window_len, dtype=float) / target_fs)
    interp_vals = np.interp(target_ts, ts, vals)
    return target_ts, interp_vals


def build_scrolling_series(history, now_ts, shift_seconds=0.0, normalize=True, sign=1.0):
    x_axis = np.linspace(0.0, REFRESH_TIME, TOTAL_LEN)
    y_axis = np.full(TOTAL_LEN, np.nan)
    valid_pts = []

    for ts, value in history:
        age = now_ts - (ts + shift_seconds)
        if 0.0 <= age <= REFRESH_TIME:
            valid_pts.append((REFRESH_TIME - age, sign * value))

    if not valid_pts:
        return y_axis

    valid_pts.sort(key=lambda item: item[0])
    xs = np.array([item[0] for item in valid_pts], dtype=float)
    ys = np.array([item[1] for item in valid_pts], dtype=float)
    if normalize:
        ys = normalize_for_plot(ys)

    if len(xs) == 1:
        idx = int(np.argmin(np.abs(x_axis - xs[0])))
        y_axis[idx] = ys[0]
        return y_axis

    mask = (x_axis >= xs[0]) & (x_axis <= xs[-1])
    y_axis[mask] = np.interp(x_axis[mask], xs, ys)
    return y_axis


def align_gt_to_csi(csi_ts, csi_signal, gt_history, csi_fs):
    if csi_ts is None or csi_signal is None or len(csi_signal) < max(12, int(csi_fs * 5)):
        return None

    gt_ts, gt_interp = resample_scalar_window(gt_history, target_fs=csi_fs)
    if gt_interp is None or gt_ts is None:
        return None

    csi = np.asarray(csi_signal, dtype=float)
    gt = np.asarray(gt_interp, dtype=float)

    csi = bandpass_filter(csi, BREATH_MIN_HZ, BREATH_MAX_HZ, fs=csi_fs)
    gt = bandpass_filter(gt, BREATH_MIN_HZ, BREATH_MAX_HZ, fs=csi_fs)

    if len(csi) != len(gt):
        common_len = min(len(csi), len(gt))
        csi = csi[-common_len:]
        gt = gt[-common_len:]
        csi_ts = csi_ts[-common_len:]
        gt_ts = gt_ts[-common_len:]

    csi = csi - np.mean(csi)
    gt = gt - np.mean(gt)
    csi_std = float(np.std(csi))
    gt_std = float(np.std(gt))
    if csi_std < 1e-8 or gt_std < 1e-8:
        return None

    csi = csi / csi_std
    gt = gt / gt_std

    max_lag = int(ALIGN_MAX_LAG_SECONDS * csi_fs)
    best = None

    for sign in (1.0, -1.0):
        gt_signed = gt * sign
        corr_full = np.correlate(csi, gt_signed, mode="full")
        lags = np.arange(-len(gt_signed) + 1, len(csi))
        lag_mask = np.abs(lags) <= max_lag
        if not np.any(lag_mask):
            continue

        local_corr = corr_full[lag_mask] / len(csi)
        local_lags = lags[lag_mask]
        peak_idx = int(np.argmax(np.abs(local_corr)))
        lag_samples = int(local_lags[peak_idx])
        corr_value = float(local_corr[peak_idx])

        candidate = {
            "lag_samples": lag_samples,
            "lag_seconds": lag_samples / csi_fs,
            "corr": corr_value,
            "sign": sign,
            "gt_filtered": gt_signed,
            "csi_filtered": csi,
            "gt_ts": gt_ts,
            "csi_ts": csi_ts,
        }
        if best is None or abs(candidate["corr"]) > abs(best["corr"]):
            best = candidate

    return best


def estimate_gt_bpm(gt_history, target_fs, shift_seconds=0.0, sign=1.0):
    _gt_ts, gt_interp = resample_scalar_window(gt_history, target_fs=target_fs, shift_seconds=shift_seconds)
    if gt_interp is None:
        return np.nan
    filtered = bandpass_filter(sign * gt_interp, BREATH_MIN_HZ, BREATH_MAX_HZ, fs=target_fs)
    bpm, _freqs, _mags = estimate_rate_from_signal(filtered, target_fs)
    return bpm


def pca_fuse_projections(projections, weights):
    mat = np.asarray(projections, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 10:
        return None

    mat = mat - np.mean(mat, axis=1, keepdims=True)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    if len(weights) != mat.shape[0]:
        return None

    weights = np.clip(weights, 1e-8, None)
    x = mat.T * np.sqrt(weights)[None, :]
    x = x - np.mean(x, axis=0, keepdims=True)
    cov = x.T @ x
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, np.argmax(eigvals)]
    fused = x @ principal

    ref = mat[np.argmax(weights)]
    corr = np.corrcoef(fused, ref)[0, 1]
    if np.isfinite(corr) and corr < 0:
        fused = -fused

    return np.asarray(fused, dtype=float)


def farsense_process_one_chain(window_ts, window_data, fs):
    if window_ts is None or window_data is None or window_data.shape[0] < max(16, int(fs * 5)):
        return None

    projections = []
    thetas = []
    bnrs = []
    periodic_scores = []
    fft_list = []

    for sc in range(window_data.shape[1]):
        smooth_ratio = sg_smooth_complex(window_data[:, sc])
        proj, theta, bnr, freqs, fft_mag = best_projection(smooth_ratio, fs)
        ac = normalized_autocorr(proj)
        period_score, _peak_lag = periodicity_score(ac, fs)
        projections.append(proj)
        thetas.append(theta)
        bnrs.append(bnr)
        periodic_scores.append(period_score)
        fft_list.append((freqs, fft_mag))

    bnrs = np.asarray(bnrs, dtype=float)
    periodic_scores = np.asarray(periodic_scores, dtype=float)
    max_bnr = float(np.max(bnrs))
    if max_bnr < 1e-10:
        return None

    good_idx = np.where(bnrs >= BNR_THRESH * max_bnr)[0]
    if len(good_idx) == 0:
        return None

    combined_ac = np.zeros(window_data.shape[0], dtype=float)
    for sc_idx in good_idx:
        combined_ac += bnrs[sc_idx] * normalized_autocorr(projections[sc_idx])

    peak_lag = first_peak_from_autocorr(combined_ac, fs)
    if peak_lag is None or peak_lag <= 0:
        return None

    bpm = 60.0 * fs / peak_lag
    breath_likeness = bnrs * np.clip(periodic_scores, 0.0, None)
    best_sc = int(good_idx[np.argmax(breath_likeness[good_idx])])
    display_pattern = projections[best_sc]
    display_bpm = float(bpm)
    display_source = "single-subcarrier"

    selected_proj = np.array([projections[int(idx)] for idx in good_idx], dtype=float)
    selected_weights = bnrs[good_idx]
    pca_pattern = pca_fuse_projections(selected_proj, selected_weights)
    if pca_pattern is not None:
        pca_ac = normalized_autocorr(pca_pattern)
        pca_score, pca_peak_lag = periodicity_score(pca_ac, fs)
        pca_bnr, _pca_freqs, _pca_fft = compute_bnr(pca_pattern, fs)
        pca_likeness = pca_bnr * max(pca_score, 0.0)
        if pca_peak_lag is not None and pca_likeness > float(breath_likeness[best_sc]):
            display_pattern = pca_pattern
            display_bpm = float(60.0 * fs / pca_peak_lag)
            display_source = "pca-fusion"

    best_freqs, best_fft = fft_list[best_sc]
    quality = float(combined_ac[peak_lag]) * float(np.sum(bnrs[good_idx]))

    return {
        "window_ts": window_ts,
        "effective_fs": float(fs),
        "pattern": np.asarray(display_pattern, dtype=float),
        "bpm": display_bpm,
        "best_subcarrier": best_sc,
        "best_theta": float(thetas[best_sc]),
        "good_count": int(len(good_idx)),
        "quality": quality,
        "fft_freqs": best_freqs,
        "fft_mags": best_fft,
        "resp_source": display_source,
    }


def estimate_best_chain():
    best_chain = None
    best_result = None

    for chain, cache in chain_caches.items():
        window_ts, window_data, fs = resample_complex_window(list(cache))
        result = farsense_process_one_chain(window_ts, window_data, fs) if fs is not None else None
        if result is None:
            continue
        if best_result is None or result["quality"] > best_result["quality"]:
            best_chain = chain
            best_result = result

    return best_chain, best_result


def handle_csi_frame_locked(scaled_frame, now_ts, last_estimate_time):
    global breathing_bpm, gt_breathing_bpm, fft_freqs_global, fft_mags_global
    global best_chain_global, best_subcarrier_global, best_theta_pi_global
    global good_subcarrier_count, quality_score_global
    global alignment_lag_sec_global, alignment_corr_global, alignment_sign_global
    global display_gt_aligned, display_gt_raw
    global effective_fs_global

    ratios = extract_chain_ratios(scaled_frame[:N_SUBCARRIERS])
    preview_value = preview_from_ratios(ratios)
    csi_preview_history.append((now_ts, preview_value))
    for chain, ratio in ratios.items():
        chain_caches[chain].append((now_ts, ratio))
        prune_old_samples(chain_caches[chain], now_ts)

    display_gt_raw = list(build_scrolling_series(resp_gt_history, now_ts, normalize=True, sign=1.0))
    display_gt_aligned = list(display_gt_raw)

    if best_chain_global is None or np.isnan(breathing_bpm):
        display_resp_pattern[:] = list(build_scrolling_series(csi_preview_history, now_ts, normalize=True, sign=1.0))

    if last_estimate_time == 0.0:
        return now_ts

    if now_ts - last_estimate_time < ESTIMATE_EVERY_SECONDS:
        return last_estimate_time

    best_chain, result = estimate_best_chain()
    if result is None:
        return now_ts

    best_chain_global = best_chain
    best_subcarrier_global = result["best_subcarrier"]
    best_theta_pi_global = result["best_theta"] / np.pi
    good_subcarrier_count = result["good_count"]
    quality_score_global = float(result["quality"])
    effective_fs_global = float(result["effective_fs"])
    bpm_history.append(float(result["bpm"]))
    breathing_bpm = float(np.median(np.asarray(bpm_history, dtype=float)))
    fft_freqs_global = result["fft_freqs"]
    fft_mags_global = result["fft_mags"]

    resp_pattern = bandpass_filter(result["pattern"], BREATH_MIN_HZ, BREATH_MAX_HZ, fs=effective_fs_global)
    latest_csi_window_history.clear()
    for ts_item, val_item in zip(result["window_ts"], resp_pattern):
        latest_csi_window_history.append((float(ts_item), float(val_item)))

    resp_plot = normalize_for_plot(resp_pattern)
    if len(resp_plot) >= TOTAL_LEN:
        display_resp_pattern[:] = list(resp_plot[-TOTAL_LEN:])
    else:
        display_resp_pattern[:] = list(linear_interp(resp_plot, TOTAL_LEN))

    align_info = align_gt_to_csi(result["window_ts"], resp_pattern, resp_gt_history, effective_fs_global)
    if align_info is not None:
        alignment_lag_sec_global = float(align_info["lag_seconds"])
        alignment_corr_global = float(align_info["corr"])
        alignment_sign_global = float(align_info["sign"])

        latest_gt_window_history.clear()
        for ts_item, val_item in zip(align_info["gt_ts"], align_info["gt_filtered"]):
            latest_gt_window_history.append((float(ts_item), float(val_item)))

        gt_breathing_bpm = estimate_gt_bpm(
            resp_gt_history,
            target_fs=effective_fs_global,
            shift_seconds=alignment_lag_sec_global,
            sign=alignment_sign_global,
        )

        display_gt_aligned = list(
            build_scrolling_series(
                latest_gt_window_history,
                now_ts,
                shift_seconds=alignment_lag_sec_global,
                normalize=True,
                sign=1.0,
            )
        )
        display_gt_raw = list(
            build_scrolling_series(
                resp_gt_history,
                now_ts,
                shift_seconds=alignment_lag_sec_global,
                normalize=True,
                sign=alignment_sign_global,
            )
        )
    else:
        display_gt_aligned = list(build_scrolling_series(resp_gt_history, now_ts, normalize=True, sign=1.0))

    return now_ts


# ============================================================
# Threads
# ============================================================
class GetDataThread(threading.Thread):
    def __init__(self, device):
        super().__init__(daemon=True)
        self.device = device
        self.address = ("0.0.0.0", CSI_PORT)
        self.csidata = csiread.Intel(None, N_TX, N_RX)

    def run(self):
        global input_rate_hz_global, csi_packets_global, csi_status_global, csi_source_global

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(1.0)
        bind_ok = False
        bind_errors = []
        csi_source_global = "udp-live"

        for host in candidate_bind_addresses(self.address[0]):
            try:
                sock.bind((host, self.address[1]))
                self.address = (host, self.address[1])
                csi_status_global = f"LISTENING {self.address[0]}:{self.address[1]}"
                print(f"[CSI] Listening on UDP {self.address[0]}:{self.address[1]}")
                bind_ok = True
                break
            except OSError as exc:
                bind_errors.append(f"{host}:{self.address[1]} -> {exc}")

        if not bind_ok:
            csi_status_global = f"BIND FAILED: {' | '.join(bind_errors)}"
            print(f"[CSI] Bind failed: {' | '.join(bind_errors)}")
            return

        count = 0
        last_rate_time = time.time()
        last_rate_count = 0
        last_estimate_time = 0.0
        last_accept_ts = None

        while running:
            try:
                data, _ = sock.recvfrom(4096)
            except socket.timeout:
                csi_status_global = f"WAITING PACKETS on {self.address[1]}"
                print(f"[CSI] No UDP packets received on port {self.address[1]} in the last 1s")
                continue

            if self.csidata.pmsg(data) != 0xBB:
                csi_status_global = "NON-INTEL PACKET"
                continue

            scaled = self.csidata.get_scaled_csi()[0]
            if scaled.shape[0] < N_SUBCARRIERS:
                csi_status_global = f"SHORT CSI: {scaled.shape[0]} subcarriers"
                continue

            now_ts = time.time()
            if last_accept_ts is not None and (now_ts - last_accept_ts) < (1.0 / INPUT_THROTTLE_FS):
                continue
            last_accept_ts = now_ts

            with data_lock:
                try:
                    last_estimate_time = handle_csi_frame_locked(scaled[:N_SUBCARRIERS], now_ts, last_estimate_time)
                except Exception as exc:
                    csi_status_global = f"ESTIMATE ERROR: {exc}"
                    print(f"[CSI] CSI frame handling failed: {exc}")
                    last_estimate_time = now_ts

            count += 1
            csi_packets_global = count
            csi_status_global = "CSI OK"

            now = time.time()
            if now - last_rate_time >= 1.0:
                rate = (count - last_rate_count) / (now - last_rate_time)
                input_rate_hz_global = float(rate)
                breath_text = "N/A" if np.isnan(breathing_bpm) else f"{breathing_bpm:.2f}"
                gt_text = "N/A" if np.isnan(gt_breathing_bpm) else f"{gt_breathing_bpm:.2f}"
                chain_text = "N/A" if best_chain_global is None else str(best_chain_global)
                lag_ms = alignment_lag_sec_global * 1000.0
                corr_text = "N/A" if np.isnan(alignment_corr_global) else f"{alignment_corr_global:.3f}"
                print(
                    f"[CSI] rate={rate:.1f}Hz | chain={chain_text} | resp={breath_text} bpm | "
                    f"gt={gt_text} bpm | lag={lag_ms:.0f} ms | corr={corr_text} | packets={csi_packets_global}"
                )
                last_rate_time = now
                last_rate_count = count


class ReplayCSIThread(threading.Thread):
    def __init__(self, dat_path, replay_speed=20.0):
        super().__init__(daemon=True)
        self.dat_path = Path(dat_path)
        self.replay_speed = max(float(replay_speed), 0.1)

    def run(self):
        global input_rate_hz_global, csi_packets_global, csi_status_global, csi_source_global

        if not self.dat_path.exists():
            csi_status_global = f"REPLAY FILE NOT FOUND: {self.dat_path}"
            print(f"[CSI-REPLAY] File not found: {self.dat_path}")
            return

        csi_source_global = f"replay:{self.dat_path.name}"
        reader = csiread.Intel(str(self.dat_path), N_TX, N_RX)
        reader.read()
        scaled_all = reader.get_scaled_csi()[:, :N_SUBCARRIERS, :, :]
        ts_all = np.asarray(reader.timestamp_low, dtype=float) / 1e6
        if len(ts_all) != len(scaled_all):
            ts_all = np.arange(len(scaled_all), dtype=float) / 1000.0

        if len(ts_all) < 2:
            csi_status_global = "REPLAY DATA TOO SHORT"
            print(f"[CSI-REPLAY] Not enough frames in {self.dat_path}")
            return

        csi_status_global = f"REPLAYING {self.dat_path.name}"
        print(f"[CSI-REPLAY] Replaying {self.dat_path} at x{self.replay_speed:.1f}")

        real_start = time.time()
        logical_start = real_start
        ts0 = float(ts_all[0])
        last_estimate_time = 0.0
        last_rate_time = time.time()
        last_rate_count = 0
        last_accept_ts = None

        for idx, (frame_ts, scaled) in enumerate(zip(ts_all, scaled_all), start=1):
            if not running:
                break

            target_elapsed = (float(frame_ts) - ts0) / self.replay_speed
            sleep_time = target_elapsed - (time.time() - real_start)
            if sleep_time > 0:
                time.sleep(min(sleep_time, 0.05))

            now_ts = logical_start + (float(frame_ts) - ts0)
            if last_accept_ts is not None and (now_ts - last_accept_ts) < (1.0 / INPUT_THROTTLE_FS):
                continue
            last_accept_ts = now_ts
            with data_lock:
                try:
                    last_estimate_time = handle_csi_frame_locked(scaled, now_ts, last_estimate_time)
                except Exception as exc:
                    csi_status_global = f"REPLAY ERROR: {exc}"
                    print(f"[CSI-REPLAY] Frame handling failed: {exc}")
                    continue

            csi_packets_global = idx
            csi_status_global = "CSI REPLAY OK"

            now = time.time()
            if now - last_rate_time >= 1.0:
                rate = (idx - last_rate_count) / (now - last_rate_time)
                input_rate_hz_global = float(rate)
                breath_text = "N/A" if np.isnan(breathing_bpm) else f"{breathing_bpm:.2f}"
                print(
                    f"[CSI-REPLAY] frame={idx}/{len(scaled_all)} | rate={rate:.1f}Hz | "
                    f"resp={breath_text} bpm | source={csi_source_global}"
                )
                last_rate_time = now
                last_rate_count = idx


class GetNeuLogThread(threading.Thread):
    def __init__(self, enabled=True):
        super().__init__(daemon=True)
        self.reader = None
        self.enabled = enabled

    def run(self):
        if not self.enabled:
            print("[NeuLog] Disabled by argument")
            return
        if NeuLogReader is None:
            print(f"[NeuLog] Disabled: {NEULOG_IMPORT_ERROR}")
            return

        try:
            self.reader = NeuLogReader()
        except Exception as exc:
            print(f"[NeuLog] Disabled: cannot open device: {exc}")
            return

        while running:
            try:
                resp, _pulse = self.reader.read()
                now_ts = time.time()
                with data_lock:
                    resp_gt_history.append((now_ts, float(resp)))
                    prune_old_samples(resp_gt_history, now_ts, keep_seconds=RAW_CACHE_SECONDS)
            except Exception as exc:
                print(f"[NeuLog] Error: {exc}")
            time.sleep(NEULOG_POLL_SECONDS)


# ============================================================
# Plotting
# ============================================================
def realtime_plot(device, headless_seconds=0.0, replay_dat=None, replay_speed=20.0, disable_neulog=False):
    global running

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.0, 1.1, 0.8], hspace=0.35)
    ax_resp = fig.add_subplot(gs[0, 0])
    ax_fft = fig.add_subplot(gs[1, 0])
    ax_info = fig.add_subplot(gs[2, 0])

    def on_close(_event):
        global running
        running = False
        print("Window closed, stopping threads...")

    fig.canvas.mpl_connect("close_event", on_close)

    time_axis = np.linspace(0.0, REFRESH_TIME, TOTAL_LEN)

    for ax in [ax_resp, ax_fft]:
        ax.tick_params(axis="both", colors="white")
        ax.grid(True, linestyle="--", alpha=0.3)

    ax_resp.set_xlim(0.0, REFRESH_TIME)
    ax_resp.set_ylim(-1.5, 1.5)
    ax_resp.set_title("FarSense-style respiration with CSI / NeuLog time alignment", color="white")
    ax_resp.set_xlabel("Time (s)", color="white")
    ax_resp.set_ylabel("Normalized amplitude", color="white")

    ax_fft.set_xlim(0.0, BREATH_MAX_HZ * 1.1)
    ax_fft.set_ylim(0.0, 1.0)
    ax_fft.set_title("Best subcarrier respiration spectrum", color="white")
    ax_fft.set_xlabel("Frequency (Hz)", color="white")
    ax_fft.set_ylabel("Normalized magnitude", color="white")
    ax_fft.axvspan(
        BREATH_MIN_HZ,
        BREATH_MAX_HZ,
        alpha=0.10,
        color="yellow",
        label=f"{int(BREATH_MIN_HZ * 60)}-{int(BREATH_MAX_HZ * 60)} bpm",
    )
    ax_fft.legend(loc="upper right", fontsize=8)

    ax_info.axis("off")

    line_resp, = ax_resp.plot(time_axis, [np.nan] * TOTAL_LEN, color="yellow", lw=1.4, label="CSI respiration")
    line_gt, = ax_resp.plot(time_axis, [np.nan] * TOTAL_LEN, color="cyan", lw=1.2, label="NeuLog aligned")
    line_gt_raw, = ax_resp.plot(time_axis, [np.nan] * TOTAL_LEN, color="#5dade2", lw=0.8, alpha=0.35, label="NeuLog raw")
    line_fft, = ax_fft.plot([], [], color="yellow", lw=1.2)
    ax_resp.legend(loc="upper right")

    info_main = ax_resp.text(0.02, 0.92, "", transform=ax_resp.transAxes, color="white", fontsize=10)
    info_aux = ax_info.text(0.02, 0.65, "", fontsize=16, color="white")
    info_hint = ax_info.text(
        0.02,
        0.20,
        "Method: CSI ratio of two receive antennas -> IQ projection -> BNR-based subcarrier selection -> autocorrelation BPM, then GT is bandpass-filtered and delay-aligned by cross-correlation.",
        fontsize=11,
        color="#bbbbbb",
    )

    task_csi = ReplayCSIThread(replay_dat, replay_speed=replay_speed) if replay_dat else GetDataThread(device)
    task_neulog = GetNeuLogThread(enabled=not disable_neulog)
    task_csi.start()
    task_neulog.start()

    if headless_seconds and headless_seconds > 0:
        end_time = time.time() + float(headless_seconds)
        try:
            while time.time() < end_time:
                time.sleep(1.0)
                print(
                    f"[Headless] packets={csi_packets_global} | csi={csi_status_global} | "
                    f"resp={breathing_bpm} | gt={gt_breathing_bpm} | lag={alignment_lag_sec_global:.3f}s | source={csi_source_global}"
                )
        finally:
            running = False
        return

    def animate(_):
        with data_lock:
            resp_plot = linear_interp(display_resp_pattern, TOTAL_LEN)
            gt_plot = linear_interp(display_gt_aligned, TOTAL_LEN)
            gt_raw_plot = linear_interp(display_gt_raw, TOTAL_LEN)

            line_resp.set_ydata(resp_plot)
            line_gt.set_ydata(gt_plot)
            line_gt_raw.set_ydata(gt_raw_plot)

            if fft_freqs_global is not None and fft_mags_global is not None:
                max_mag = float(np.max(fft_mags_global))
                if max_mag > 0:
                    line_fft.set_data(fft_freqs_global, fft_mags_global / max_mag)

            breath_text = "N/A" if np.isnan(breathing_bpm) else f"{breathing_bpm:.2f}"
            gt_text = "N/A" if np.isnan(gt_breathing_bpm) else f"{gt_breathing_bpm:.2f}"
            diff_text = (
                "N/A" if np.isnan(breathing_bpm) or np.isnan(gt_breathing_bpm)
                else f"{abs(breathing_bpm - gt_breathing_bpm):.2f}"
            )
            chain_text = "N/A" if best_chain_global is None else str(best_chain_global)
            sub_text = "N/A" if best_subcarrier_global is None else str(best_subcarrier_global)
            theta_text = "N/A" if np.isnan(best_theta_pi_global) else f"{best_theta_pi_global:.2f}pi"
            rate_text = "N/A" if np.isnan(input_rate_hz_global) else f"{input_rate_hz_global:.1f}"
            corr_text = "N/A" if np.isnan(alignment_corr_global) else f"{alignment_corr_global:.3f}"

            info_main.set_text(
                f"CSI Resp={breath_text} BPM | GT Resp={gt_text} BPM | Abs Diff={diff_text} BPM | "
                f"input={rate_text} Hz | chain={chain_text} | subcarrier={sub_text} | theta={theta_text}"
            )
            info_aux.set_text(
                f"GT lag={alignment_lag_sec_global * 1000.0:.0f} ms | corr={corr_text} | "
                f"good_sc={good_subcarrier_count} | quality={quality_score_global:.4f} | "
                f"csi={csi_status_global} | source={csi_source_global} | packets={csi_packets_global}"
            )

        return line_resp, line_gt, line_gt_raw, line_fft, info_main, info_aux, info_hint

    animation.FuncAnimation(fig, animate, interval=100, blit=True, cache_frame_data=False)
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="intel", choices=["intel"])
    parser.add_argument("--headless-seconds", type=float, default=0.0)
    parser.add_argument("--replay-dat", type=str, default="")
    parser.add_argument("--replay-speed", type=float, default=20.0)
    parser.add_argument("--disable-neulog", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    realtime_plot(
        args.device,
        headless_seconds=args.headless_seconds,
        replay_dat=(args.replay_dat or None),
        replay_speed=args.replay_speed,
        disable_neulog=args.disable_neulog,
    )
