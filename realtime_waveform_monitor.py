#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import math
import time
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle


ROOT = Path(__file__).resolve().parent
DEFAULT_XLSX = ROOT / "ml_runs" / "waveform_full_comparison" / "session_0025_respiration_monitor_waveforms.xlsx"
DEFAULT_SHEET = "WaveformData"
DEFAULT_SIGNAL_COLUMN = "CNN+LSTM Enhanced Waveform"
DEFAULT_HEARTBEAT_XLSX = ROOT / "ml_runs" / "heartbeat_extraction" / "session_0025_heartbeat_monitor_waveforms.xlsx"
DEFAULT_HEARTBEAT_SHEET = "HeartbeatData"
DEFAULT_HEARTBEAT_GT_COLUMN = "GT Pulse Wave"
DEFAULT_HEARTBEAT_SIGNAL_COLUMN = "Heartbeat Enhanced Waveform"
DEFAULT_GAUGE_MIN_BPM = 10.0
DEFAULT_GAUGE_MAX_BPM = 25.0
DEFAULT_HEART_GAUGE_MIN_BPM = 50.0
DEFAULT_HEART_GAUGE_MAX_BPM = 120.0

NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "rel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pkgrel": "http://schemas.openxmlformats.org/package/2006/relationships",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a real-time rolling waveform monitor from waveform data.")
    parser.add_argument("--xlsx", default=str(DEFAULT_XLSX), help=f"Input workbook. Default: {DEFAULT_XLSX}")
    parser.add_argument("--sheet", default=DEFAULT_SHEET, help=f"Worksheet name. Default: {DEFAULT_SHEET}")
    parser.add_argument(
        "--signal-column",
        default=DEFAULT_SIGNAL_COLUMN,
        help="Column header to use as the respiratory filtered waveform.",
    )
    parser.add_argument("--heartbeat-xlsx", default=str(DEFAULT_HEARTBEAT_XLSX), help=f"Heartbeat workbook. Default: {DEFAULT_HEARTBEAT_XLSX}")
    parser.add_argument("--heartbeat-sheet", default=DEFAULT_HEARTBEAT_SHEET, help=f"Heartbeat worksheet. Default: {DEFAULT_HEARTBEAT_SHEET}")
    parser.add_argument("--heartbeat-gt-column", default=DEFAULT_HEARTBEAT_GT_COLUMN, help="Heartbeat GT column header")
    parser.add_argument(
        "--heartbeat-signal-column",
        default=DEFAULT_HEARTBEAT_SIGNAL_COLUMN,
        help="Heartbeat waveform column header used for monitoring and method comparison.",
    )
    parser.add_argument("--window-seconds", type=float, default=25.0, help="Rolling display window length. Default: 25")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier. Default: 1.0")
    parser.add_argument(
        "--step-samples",
        type=int,
        default=4,
        help="How many samples to advance per frame. Larger values scroll faster. Default: 4",
    )
    parser.add_argument(
        "--interval-ms",
        type=int,
        default=40,
        help="Animation interval in milliseconds. Default: 40",
    )
    parser.add_argument(
        "--window-normalization",
        choices=("zscore", "minmax", "none"),
        default="zscore",
        help="Normalize each rolling window independently before display. Default: zscore",
    )
    parser.add_argument(
        "--bpm-update-seconds",
        type=float,
        default=1.0,
        help="How often to recompute GT/CSI BPM from the rolling window. Default: 1.0",
    )
    return parser.parse_args()


def column_letter_to_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def get_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    values = []
    for si in root.findall("main:si", NS):
        text_parts = [node.text or "" for node in si.findall(".//main:t", NS)]
        values.append("".join(text_parts))
    return values


def get_sheet_xml_path(zf: zipfile.ZipFile, sheet_name: str) -> str:
    workbook_root = ET.fromstring(zf.read("xl/workbook.xml"))
    rel_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    target_by_rel_id: dict[str, str] = {}
    for rel in rel_root.findall("pkgrel:Relationship", NS):
        rel_id = rel.attrib.get("Id")
        target = rel.attrib.get("Target")
        if rel_id and target:
            target_by_rel_id[rel_id] = target

    for sheet in workbook_root.findall("main:sheets/main:sheet", NS):
        if sheet.attrib.get("name") != sheet_name:
            continue
        rel_id = sheet.attrib.get(f"{{{NS['rel']}}}id")
        if rel_id is None or rel_id not in target_by_rel_id:
            raise KeyError(f"Could not resolve worksheet relationship for {sheet_name}")
        target = target_by_rel_id[rel_id].lstrip("/")
        if not target.startswith("xl/"):
            target = f"xl/{target}"
        return target
    raise KeyError(f"Worksheet not found: {sheet_name}")


def parse_sheet_rows(xlsx_path: Path, sheet_name: str) -> list[list[str | float | None]]:
    with zipfile.ZipFile(xlsx_path) as zf:
        shared_strings = get_shared_strings(zf)
        sheet_xml_path = get_sheet_xml_path(zf, sheet_name)
        sheet_root = ET.fromstring(zf.read(sheet_xml_path))

    rows_out: list[list[str | float | None]] = []
    for row in sheet_root.findall("main:sheetData/main:row", NS):
        cells = {}
        for c in row.findall("main:c", NS):
            ref = c.attrib.get("r", "")
            col_idx = column_letter_to_index(ref)
            cell_type = c.attrib.get("t")
            value_node = c.find("main:v", NS)
            if value_node is None or value_node.text is None:
                cells[col_idx] = None
                continue
            raw = value_node.text
            if cell_type == "s":
                cells[col_idx] = shared_strings[int(raw)]
            elif cell_type == "b":
                cells[col_idx] = bool(int(raw))
            else:
                try:
                    num = float(raw)
                    cells[col_idx] = int(num) if num.is_integer() else num
                except ValueError:
                    cells[col_idx] = raw
        if not cells:
            continue
        max_col = max(cells)
        rows_out.append([cells.get(idx) for idx in range(max_col + 1)])
    return rows_out


def load_waveform_columns(
    xlsx_path: Path,
    sheet_name: str,
    gt_column: str,
    signal_column: str,
) -> dict[str, np.ndarray]:
    rows = parse_sheet_rows(xlsx_path, sheet_name)
    if not rows:
        raise ValueError(f"No rows found in worksheet {sheet_name}")

    header = [str(v).strip() if v is not None else "" for v in rows[0]]
    required = ["Time (s)", gt_column, signal_column]
    missing = [name for name in required if name not in header]
    if missing:
        raise KeyError(f"Missing required column(s): {missing}")

    idx_time = header.index("Time (s)")
    idx_gt = header.index(gt_column)
    idx_sig = header.index(signal_column)

    times = []
    gt = []
    sig = []
    for row in rows[1:]:
        if max(idx_time, idx_gt, idx_sig) >= len(row):
            continue
        tv = row[idx_time]
        gv = row[idx_gt]
        sv = row[idx_sig]
        if tv is None or gv is None or sv is None:
            continue
        times.append(float(tv))
        gt.append(float(gv))
        sig.append(float(sv))

    if not times:
        raise ValueError("No valid waveform rows could be parsed from Excel.")
    return {
        "time_s": np.asarray(times, dtype=np.float32),
        "gt_wave": np.asarray(gt, dtype=np.float32),
        "signal_wave": np.asarray(sig, dtype=np.float32),
    }


def normalize_display_window(y: np.ndarray, mode: str) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float32)
    if mode == "none":
        return arr
    if arr.size == 0:
        return arr
    if mode == "minmax":
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        if abs(hi - lo) < 1e-9:
            return np.zeros_like(arr)
        return 2.0 * (arr - lo) / (hi - lo) - 1.0

    centered = arr - float(np.mean(arr))
    std = float(np.std(centered))
    if std < 1e-9:
        return np.zeros_like(arr)
    return centered / std


def estimate_window_bpm_fft(y: np.ndarray, dt: float, f_min_hz: float, f_max_hz: float) -> float:
    arr = np.asarray(y, dtype=np.float32)
    if arr.size < 16:
        return float("nan")
    centered = arr - float(np.mean(arr))
    if float(np.std(centered)) < 1e-9:
        return float("nan")
    freqs = np.fft.rfftfreq(len(centered), d=dt)
    mag = np.abs(np.fft.rfft(centered))
    mask = (freqs >= f_min_hz) & (freqs <= f_max_hz)
    if not np.any(mask):
        return float("nan")
    band_freqs = freqs[mask]
    band_mag = mag[mask]
    if band_mag.size == 0 or float(np.max(band_mag)) <= 1e-12:
        return float("nan")
    return float(band_freqs[int(np.argmax(band_mag))] * 60.0)


def estimate_window_bpm(y: np.ndarray, dt: float) -> float:
    return estimate_window_bpm_fft(y, dt, 10.0 / 60.0, 37.0 / 60.0)


def estimate_window_bpm_autocorr(y: np.ndarray, dt: float) -> float:
    arr = np.asarray(y, dtype=np.float32)
    if arr.size < 32:
        return float("nan")
    centered = arr - float(np.mean(arr))
    if float(np.std(centered)) < 1e-9:
        return float("nan")
    smooth = moving_average(centered, 5)
    acf = np.correlate(smooth, smooth, mode="full")[len(smooth) - 1 :]
    if acf.size < 4:
        return float("nan")

    min_lag = max(1, int(round((60.0 / 37.0) / dt)))
    max_lag = min(len(acf) - 1, int(round((60.0 / 10.0) / dt)))
    if max_lag <= min_lag:
        return float("nan")

    band = acf[min_lag : max_lag + 1]
    if band.size == 0:
        return float("nan")
    peak_offset = int(np.argmax(band))
    peak_lag = min_lag + peak_offset
    if peak_lag <= 0:
        return float("nan")
    return float(60.0 / (peak_lag * dt))


def estimate_window_bpm_peaks(y: np.ndarray, dt: float) -> float:
    arr = np.asarray(y, dtype=np.float32)
    if arr.size < 32:
        return float("nan")
    centered = arr - float(np.mean(arr))
    smooth = moving_average(centered, 9)
    sigma = float(np.std(smooth))
    if sigma < 1e-9:
        return float("nan")

    min_interval = max(1, int(round((60.0 / 37.0) / dt)))
    peaks: list[int] = []
    last_peak = -min_interval
    threshold = 0.1 * sigma
    for idx in range(1, len(smooth) - 1):
        if idx - last_peak < min_interval:
            continue
        if smooth[idx] > smooth[idx - 1] and smooth[idx] >= smooth[idx + 1] and smooth[idx] > threshold:
            peaks.append(idx)
            last_peak = idx

    if len(peaks) < 2:
        return float("nan")
    intervals = np.diff(np.asarray(peaks, dtype=np.float32)) * dt
    intervals = intervals[(intervals >= 60.0 / 37.0) & (intervals <= 60.0 / 10.0)]
    if intervals.size == 0:
        return float("nan")
    return float(60.0 / float(np.mean(intervals)))


def estimate_window_heart_bpm_fft(y: np.ndarray, dt: float) -> float:
    return estimate_window_bpm_fft(y, dt, 0.8, 2.5)


def moving_average(y: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size <= 1 or y.size == 0:
        return y.copy()
    kernel = np.ones(kernel_size, dtype=np.float32) / float(kernel_size)
    return np.convolve(y, kernel, mode="same")


def estimate_window_heart_bpm_autocorr(y: np.ndarray, dt: float) -> float:
    arr = np.asarray(y, dtype=np.float32)
    if arr.size < 32:
        return float("nan")
    centered = arr - float(np.mean(arr))
    if float(np.std(centered)) < 1e-9:
        return float("nan")
    smooth = moving_average(centered, 5)
    acf = np.correlate(smooth, smooth, mode="full")[len(smooth) - 1 :]
    if acf.size < 4:
        return float("nan")

    min_lag = max(1, int(round((60.0 / 120.0) / dt)))
    max_lag = min(len(acf) - 1, int(round((60.0 / 50.0) / dt)))
    if max_lag <= min_lag:
        return float("nan")

    band = acf[min_lag : max_lag + 1]
    if band.size == 0:
        return float("nan")
    peak_offset = int(np.argmax(band))
    peak_lag = min_lag + peak_offset
    if peak_lag <= 0:
        return float("nan")
    return float(60.0 / (peak_lag * dt))


def estimate_window_heart_bpm_peaks(y: np.ndarray, dt: float) -> float:
    arr = np.asarray(y, dtype=np.float32)
    if arr.size < 32:
        return float("nan")
    centered = arr - float(np.mean(arr))
    smooth = moving_average(centered, 7)
    sigma = float(np.std(smooth))
    if sigma < 1e-9:
        return float("nan")

    min_interval = max(1, int(round((60.0 / 120.0) / dt)))
    peaks: list[int] = []
    last_peak = -min_interval
    threshold = 0.15 * sigma
    for idx in range(1, len(smooth) - 1):
        if idx - last_peak < min_interval:
            continue
        if smooth[idx] > smooth[idx - 1] and smooth[idx] >= smooth[idx + 1] and smooth[idx] > threshold:
            peaks.append(idx)
            last_peak = idx

    if len(peaks) < 2:
        return float("nan")
    intervals = np.diff(np.asarray(peaks, dtype=np.float32)) * dt
    intervals = intervals[(intervals >= 60.0 / 120.0) & (intervals <= 60.0 / 50.0)]
    if intervals.size == 0:
        return float("nan")
    return float(60.0 / float(np.mean(intervals)))


def bpm_to_angle_deg(bpm: float, bpm_min: float, bpm_max: float) -> float:
    if math.isnan(bpm):
        bpm = bpm_min
    clipped = min(max(bpm, bpm_min), bpm_max)
    frac = (clipped - bpm_min) / max(1e-9, bpm_max - bpm_min)
    return 210.0 - 240.0 * frac


def generate_tick_values(bpm_min: float, bpm_max: float) -> list[int]:
    if bpm_min == DEFAULT_GAUGE_MIN_BPM and bpm_max == DEFAULT_GAUGE_MAX_BPM:
        return [10, 12, 15, 18, 21, 24, 25]
    if bpm_min == DEFAULT_HEART_GAUGE_MIN_BPM and bpm_max == DEFAULT_HEART_GAUGE_MAX_BPM:
        return [50, 60, 70, 80, 90, 100, 110, 120]

    span = bpm_max - bpm_min
    if span <= 20:
        step = 3
    elif span <= 40:
        step = 5
    elif span <= 80:
        step = 10
    else:
        step = 20

    start = int(math.ceil(bpm_min / step) * step)
    ticks = [int(bpm_min)]
    val = start
    while val < bpm_max:
        if val > bpm_min:
            ticks.append(int(val))
        val += step
    if int(bpm_max) not in ticks:
        ticks.append(int(bpm_max))
    return ticks


def draw_gauge_background(ax, title: str, bpm_min: float, bpm_max: float) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.axis("off")

    theta = np.linspace(np.deg2rad(-30), np.deg2rad(210), 300)
    ax.plot(np.cos(theta), np.sin(theta), color="#444444", linewidth=2.0)

    tick_values = generate_tick_values(bpm_min, bpm_max)
    for val in tick_values:
        ang = np.deg2rad(bpm_to_angle_deg(val, bpm_min, bpm_max))
        x0, y0 = 0.78 * np.cos(ang), 0.78 * np.sin(ang)
        x1, y1 = 0.96 * np.cos(ang), 0.96 * np.sin(ang)
        ax.plot([x0, x1], [y0, y1], color="#444444", linewidth=1.4)
        lx, ly = 0.62 * np.cos(ang), 0.62 * np.sin(ang)
        ax.text(lx, ly, f"{val}", ha="center", va="center", fontsize=8, color="#333333")

    ax.add_patch(Circle((0, 0), 0.08, facecolor="#111111", edgecolor="none", zorder=4))
    ax.text(0, -0.42, title, ha="center", va="center", fontsize=9, fontweight="bold", color="#333333")


def update_gauge(ax, needle_line, value_text, bpm: float, color: str, bpm_min: float, bpm_max: float) -> None:
    ang = np.deg2rad(bpm_to_angle_deg(bpm, bpm_min, bpm_max))
    x1, y1 = 0.72 * np.cos(ang), 0.72 * np.sin(ang)
    needle_line.set_data([0.0, x1], [0.0, y1])
    needle_line.set_color(color)
    needle_line.set_linewidth(2.6)
    value_text.set_text(f"{bpm:.1f}" if not math.isnan(bpm) else "--")


def align_lengths(primary: dict[str, np.ndarray], secondary: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    n = min(len(primary["time_s"]), len(secondary["time_s"]))
    out_a = {k: v[:n] for k, v in primary.items()}
    out_b = {k: v[:n] for k, v in secondary.items()}
    return out_a, out_b


def run_monitor(
    data: dict[str, np.ndarray],
    heartbeat_data: dict[str, np.ndarray],
    signal_name: str,
    heartbeat_signal_name: str,
    window_seconds: float,
    speed: float,
    step_samples: int,
    interval_ms: int,
    window_normalization: str,
    bpm_update_seconds: float,
    gauge_min_bpm: float,
    gauge_max_bpm: float,
) -> None:
    data, heartbeat_data = align_lengths(data, heartbeat_data)
    time_axis = data["time_s"]
    gt = data["gt_wave"]
    signal = data["signal_wave"]
    heart_time_axis = heartbeat_data["time_s"]
    heart_gt = heartbeat_data["gt_wave"]
    heart_signal = heartbeat_data["signal_wave"]

    dt = float(np.median(np.diff(time_axis))) if len(time_axis) > 1 else 0.01
    window_samples = max(10, int(round(window_seconds / dt)))

    fig = plt.figure(figsize=(18, 13))
    outer = fig.add_gridspec(4, 1, height_ratios=[3.0, 1.8, 3.0, 1.8], hspace=0.32)
    resp_gs = outer[1].subgridspec(1, 2, wspace=0.30)
    heart_gs = outer[3].subgridspec(1, 2, wspace=0.30)

    ax = fig.add_subplot(outer[0, 0])
    ax_heart = fig.add_subplot(outer[2, 0], sharex=ax)
    fig.canvas.manager.set_window_title("Realtime Waveform Monitor")

    gt_line, = ax.plot([], [], color="black", linewidth=1.6, label="GT Respiration")
    sig_line, = ax.plot([], [], color="#f97316", linewidth=1.5, label="CSI Respiration")
    heart_gt_line, = ax_heart.plot([], [], color="black", linewidth=1.6, label="GT Pulse")
    heart_sig_line, = ax_heart.plot([], [], color="#22c55e", linewidth=1.5, label="CSI Pulse")

    ax.set_title("Respiration Waveform Monitoring")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Window-normalized amplitude" if window_normalization != "none" else "Amplitude")
    if window_normalization == "zscore":
        ax.set_ylim(-3.5, 3.5)
    elif window_normalization == "minmax":
        ax.set_ylim(-1.2, 1.2)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="upper right")

    ax_heart.set_title("Pulse Waveform Monitoring")
    ax_heart.set_xlabel("Time (s)")
    ax_heart.set_ylabel("Window-normalized amplitude" if window_normalization != "none" else "Amplitude")
    if window_normalization == "zscore":
        ax_heart.set_ylim(-3.5, 3.5)
    elif window_normalization == "minmax":
        ax_heart.set_ylim(-1.2, 1.2)
    ax_heart.grid(True, linestyle="--", alpha=0.25)
    ax_heart.legend(loc="upper right")

    gt_resp_gauge_ax = fig.add_subplot(resp_gs[0, 0])
    csi_resp_gauge_ax = fig.add_subplot(resp_gs[0, 1])

    draw_gauge_background(gt_resp_gauge_ax, "GT BrPM", gauge_min_bpm, gauge_max_bpm)
    draw_gauge_background(csi_resp_gauge_ax, "CSI BrPM", gauge_min_bpm, gauge_max_bpm)

    gt_resp_needle, = gt_resp_gauge_ax.plot([], [], color="#111111")
    csi_resp_needle, = csi_resp_gauge_ax.plot([], [], color="#8b5cf6")

    gt_resp_value_text = gt_resp_gauge_ax.text(0, -0.15, "--", ha="center", va="center", fontsize=11, fontweight="bold", color="#111111")
    csi_resp_value_text = csi_resp_gauge_ax.text(0, -0.15, "--", ha="center", va="center", fontsize=11, fontweight="bold", color="#8b5cf6")

    gt_heart_gauge_ax = fig.add_subplot(heart_gs[0, 0])
    csi_heart_gauge_ax = fig.add_subplot(heart_gs[0, 1])

    draw_gauge_background(gt_heart_gauge_ax, "GT BPM", DEFAULT_HEART_GAUGE_MIN_BPM, DEFAULT_HEART_GAUGE_MAX_BPM)
    draw_gauge_background(csi_heart_gauge_ax, "CSI BPM", DEFAULT_HEART_GAUGE_MIN_BPM, DEFAULT_HEART_GAUGE_MAX_BPM)

    gt_heart_needle, = gt_heart_gauge_ax.plot([], [], color="#111111")
    csi_heart_needle, = csi_heart_gauge_ax.plot([], [], color="#ef4444")

    gt_heart_value_text = gt_heart_gauge_ax.text(0, -0.15, "--", ha="center", va="center", fontsize=11, fontweight="bold", color="#111111")
    csi_heart_value_text = csi_heart_gauge_ax.text(0, -0.15, "--", ha="center", va="center", fontsize=11, fontweight="bold", color="#ef4444")

    start_idx = 0
    advance = max(1, step_samples)
    step_seconds = advance * dt
    bpm_update_seconds = max(dt, float(bpm_update_seconds))
    last_resp_gt_acf_bpm = float("nan")
    last_resp_acf_bpm = float("nan")
    last_heart_gt_peak_bpm = float("nan")
    last_heart_peak_bpm = float("nan")
    last_bpm_update_window_start = float("-inf")

    def draw_window(idx: int) -> None:
        nonlocal last_resp_gt_acf_bpm
        nonlocal last_resp_acf_bpm
        nonlocal last_heart_gt_peak_bpm
        nonlocal last_heart_peak_bpm
        nonlocal last_bpm_update_window_start

        end_idx = min(len(time_axis), idx + window_samples)
        if end_idx - idx < window_samples:
            idx = max(0, len(time_axis) - window_samples)
            end_idx = len(time_axis)

        x = time_axis[idx:end_idx]
        raw_gt = gt[idx:end_idx]
        raw_sig = signal[idx:end_idx]
        heart_x = heart_time_axis[idx:end_idx]
        raw_heart_gt = heart_gt[idx:end_idx]
        raw_heart_sig = heart_signal[idx:end_idx]

        y_gt = normalize_display_window(raw_gt, window_normalization)
        y_sig = normalize_display_window(raw_sig, window_normalization)
        y_heart_gt = normalize_display_window(raw_heart_gt, window_normalization)
        y_heart_sig = normalize_display_window(raw_heart_sig, window_normalization)

        gt_line.set_data(x, y_gt)
        sig_line.set_data(x, y_sig)
        heart_gt_line.set_data(heart_x, y_heart_gt)
        heart_sig_line.set_data(heart_x, y_heart_sig)
        ax.set_xlim(float(x[0]), float(x[-1]) if len(x) else window_seconds)
        ax_heart.set_xlim(float(heart_x[0]), float(heart_x[-1]) if len(heart_x) else window_seconds)

        if window_normalization == "none":
            win_min = float(min(np.min(y_gt), np.min(y_sig)))
            win_max = float(max(np.max(y_gt), np.max(y_sig)))
            pad = max(0.1, 0.08 * (win_max - win_min if win_max > win_min else 1.0))
            ax.set_ylim(win_min - pad, win_max + pad)

            heart_min = float(min(np.min(y_heart_gt), np.min(y_heart_sig)))
            heart_max = float(max(np.max(y_heart_gt), np.max(y_heart_sig)))
            heart_pad = max(0.1, 0.08 * (heart_max - heart_min if heart_max > heart_min else 1.0))
            ax_heart.set_ylim(heart_min - heart_pad, heart_max + heart_pad)

        window_start_time = float(x[0]) if len(x) else 0.0
        if (
            math.isnan(last_resp_gt_acf_bpm)
            or math.isnan(last_resp_acf_bpm)
            or (window_start_time - last_bpm_update_window_start) >= bpm_update_seconds
        ):
            last_resp_gt_acf_bpm = estimate_window_bpm_autocorr(raw_gt, dt)
            last_resp_acf_bpm = estimate_window_bpm_autocorr(raw_sig, dt)
            last_heart_gt_peak_bpm = estimate_window_heart_bpm_peaks(raw_heart_gt, dt)
            last_heart_peak_bpm = estimate_window_heart_bpm_peaks(raw_heart_sig, dt)
            last_bpm_update_window_start = window_start_time

        update_gauge(gt_resp_gauge_ax, gt_resp_needle, gt_resp_value_text, last_resp_gt_acf_bpm, "#111111", gauge_min_bpm, gauge_max_bpm)
        update_gauge(csi_resp_gauge_ax, csi_resp_needle, csi_resp_value_text, last_resp_acf_bpm, "#8b5cf6", gauge_min_bpm, gauge_max_bpm)
        update_gauge(
            gt_heart_gauge_ax,
            gt_heart_needle,
            gt_heart_value_text,
            last_heart_gt_peak_bpm,
            "#111111",
            DEFAULT_HEART_GAUGE_MIN_BPM,
            DEFAULT_HEART_GAUGE_MAX_BPM,
        )
        update_gauge(
            csi_heart_gauge_ax,
            csi_heart_needle,
            csi_heart_value_text,
            last_heart_peak_bpm,
            "#ef4444",
            DEFAULT_HEART_GAUGE_MIN_BPM,
            DEFAULT_HEART_GAUGE_MAX_BPM,
        )
        fig.canvas.draw_idle()

    draw_window(start_idx)
    fig.tight_layout()
    plt.ion()
    plt.show(block=False)

    last_wall = time.perf_counter()
    carry = 0.0
    max_start = max(0, len(time_axis) - window_samples)

    while plt.fignum_exists(fig.number):
        now = time.perf_counter()
        elapsed = now - last_wall
        last_wall = now
        carry += elapsed * speed

        updated = False
        while carry >= step_seconds:
            carry -= step_seconds
            updated = True
            if start_idx >= max_start:
                start_idx = 0
            else:
                start_idx = min(start_idx + advance, max_start)

        if updated:
            draw_window(start_idx)

        plt.pause(max(0.001, interval_ms / 1000.0))


def main() -> None:
    args = parse_args()
    xlsx_path = Path(args.xlsx).resolve()
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Workbook not found: {xlsx_path}")

    data = load_waveform_columns(xlsx_path, args.sheet, "GT Waveform", args.signal_column)

    heartbeat_xlsx_path = Path(args.heartbeat_xlsx).resolve()
    if not heartbeat_xlsx_path.exists():
        raise FileNotFoundError(f"Heartbeat workbook not found: {heartbeat_xlsx_path}")
    heartbeat_data = load_waveform_columns(
        heartbeat_xlsx_path,
        args.heartbeat_sheet,
        args.heartbeat_gt_column,
        args.heartbeat_signal_column,
    )

    run_monitor(
        data=data,
        heartbeat_data=heartbeat_data,
        signal_name=args.signal_column,
        heartbeat_signal_name=args.heartbeat_signal_column,
        window_seconds=args.window_seconds,
        speed=max(0.05, float(args.speed)),
        step_samples=max(1, int(args.step_samples)),
        interval_ms=max(10, int(args.interval_ms)),
        window_normalization=args.window_normalization,
        bpm_update_seconds=max(0.1, float(args.bpm_update_seconds)),
        gauge_min_bpm=DEFAULT_GAUGE_MIN_BPM,
        gauge_max_bpm=DEFAULT_GAUGE_MAX_BPM,
    )


if __name__ == "__main__":
    main()
