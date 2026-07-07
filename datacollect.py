"""
Collect live CSI and NeuLog GT into a local synchronized dataset.

Examples:
    python datacollect.py --output data\\session_001.npz
    python datacollect.py --output data\\session_002.npz --duration 300
"""

import argparse
import json
import socket
import threading
import time
from pathlib import Path

import csiread
import numpy as np

from get_csi_ratio import get_ratio
from ml_features import N_SUBCARRIERS
from neulog_reader import NeuLogReader


def reduce_ratio_to_subcarrier_vector(x_ratio):
    x_ratio = np.asarray(x_ratio)

    if x_ratio.ndim == 1:
        sc_ratio = x_ratio
    elif x_ratio.ndim == 2:
        if x_ratio.shape[0] == N_SUBCARRIERS:
            sc_ratio = np.mean(x_ratio, axis=1)
        else:
            sc_ratio = np.mean(x_ratio, axis=0)
    else:
        sc_ratio = np.mean(x_ratio, axis=tuple(range(x_ratio.ndim - 1)))

    return np.asarray(sc_ratio, dtype=np.complex128).reshape(-1)


class DatasetRecorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.start_time = time.time()
        self.csi = []
        self.csi_ts = []
        self.gt = []
        self.gt_ts = []
        self.pulse = []
        self.pulse_ts = []

    def record_csi(self, sc_ratio, timestamp):
        with self.lock:
            self.csi.append(np.asarray(sc_ratio, dtype=np.complex128))
            self.csi_ts.append(float(timestamp))

    def record_gt(self, resp, pulse, timestamp):
        with self.lock:
            self.gt.append(float(resp))
            self.gt_ts.append(float(timestamp))
            self.pulse.append(float(pulse))
            self.pulse_ts.append(float(timestamp))

    def snapshot_counts(self):
        with self.lock:
            return len(self.csi), len(self.gt)

    def save(self, output_path, duration_limit=None):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with self.lock:
            csi = np.asarray(self.csi, dtype=np.complex128)
            csi_ts = np.asarray(self.csi_ts, dtype=float)
            gt = np.asarray(self.gt, dtype=float)
            gt_ts = np.asarray(self.gt_ts, dtype=float)
            pulse = np.asarray(self.pulse, dtype=float)
            pulse_ts = np.asarray(self.pulse_ts, dtype=float)

        meta = {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_limit_sec": duration_limit,
            "csi_frames": int(len(csi)),
            "gt_samples": int(len(gt)),
            "subcarriers": int(N_SUBCARRIERS),
            "format": "synchronized_capture_v1",
        }

        np.savez_compressed(
            output_path,
            csi=csi,
            csi_ts=csi_ts,
            gt=gt,
            gt_ts=gt_ts,
            pulse=pulse,
            pulse_ts=pulse_ts,
            meta=json.dumps(meta, ensure_ascii=True),
        )


class CsiCollectorThread(threading.Thread):
    def __init__(self, recorder, udp_host="0.0.0.0", udp_port=10010):
        super().__init__()
        self.recorder = recorder
        self.address = (udp_host, udp_port)
        self.csidata = csiread.Intel(None, 3, 3)

    def run(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(self.address)
            sock.settimeout(0.5)

            count = 0
            last_report = time.time()
            last_count = 0

            while RUN_EVENT.is_set():
                try:
                    data, _ = sock.recvfrom(4096)
                except socket.timeout:
                    continue

                if self.csidata.pmsg(data) != 0xBB:
                    continue

                scaled = self.csidata.get_scaled_csi()[0]
                x_ratio = get_ratio(scaled)
                sc_ratio = reduce_ratio_to_subcarrier_vector(x_ratio)
                if sc_ratio.shape[0] != N_SUBCARRIERS:
                    print(
                        f"[CSI] Skip frame: expected {N_SUBCARRIERS}, got {sc_ratio.shape[0]}"
                    )
                    continue

                now = time.time()
                self.recorder.record_csi(sc_ratio, now)
                count += 1

                if now - last_report >= 1.0:
                    rate = (count - last_count) / (now - last_report)
                    total_csi, total_gt = self.recorder.snapshot_counts()
                    print(
                        f"[CSI] {rate:.1f} samples/s | saved CSI={total_csi} GT={total_gt}"
                    )
                    last_report = now
                    last_count = count


class NeuLogCollectorThread(threading.Thread):
    def __init__(self, recorder):
        super().__init__()
        self.recorder = recorder
        self.reader = NeuLogReader()

    def run(self):
        while RUN_EVENT.is_set():
            try:
                resp, pulse = self.reader.read()
                now = time.time()
                self.recorder.record_gt(float(resp), float(pulse), now)
                print(f"[NeuLog] Resp={resp} Pulse={pulse}")
            except Exception as exc:
                print(f"[NeuLog] Error: {exc}")
            time.sleep(0.05)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        required=True,
        help="Output .npz dataset path, for example data\\session_001.npz",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional record duration in seconds. Use 0 to run until Ctrl+C.",
    )
    parser.add_argument("--udp-host", default="0.0.0.0")
    parser.add_argument("--udp-port", type=int, default=10010)
    return parser.parse_args()


def main():
    args = parse_args()
    recorder = DatasetRecorder()

    workers = [
        CsiCollectorThread(recorder, udp_host=args.udp_host, udp_port=args.udp_port),
        NeuLogCollectorThread(recorder),
    ]

    for worker in workers:
        worker.start()

    print(f"[Collect] Saving to {Path(args.output).resolve()}")
    if args.duration > 0:
        print(f"[Collect] Recording for {args.duration:.1f} seconds.")
    else:
        print("[Collect] Recording until Ctrl+C.")

    start = time.time()
    try:
        while RUN_EVENT.is_set():
            if args.duration > 0 and time.time() - start >= args.duration:
                break
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("[Collect] Stopping on Ctrl+C.")

    RUN_EVENT.clear()
    for worker in workers:
        worker.join(timeout=1.5)

    recorder.save(args.output, duration_limit=args.duration or None)
    total_csi, total_gt = recorder.snapshot_counts()
    print(f"[Collect] Done. Saved CSI={total_csi}, GT={total_gt}")


RUN_EVENT = threading.Event()
RUN_EVENT.set()


if __name__ == "__main__":
    main()
