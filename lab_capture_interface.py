"""
Record and replay lab CSI/NeuLog data through the same interfaces used online.

Why this file exists:
1. In the lab, record the exact Intel CSI UDP payloads plus NeuLog GT.
2. At home, replay the exact same UDP payloads back to port 10010.
3. Existing algorithm scripts can keep reading CSI from UDP exactly as before.
4. Existing scripts that use NeuLogReader can also replay GT by setting
   NEULOG_REPLAY_FILE to the same capture file.

Typical workflow
----------------
Lab capture:
    python lab_capture_interface.py record --output captures\\session_001.npz

Home replay of CSI packets:
    python lab_capture_interface.py replay --input captures\\session_001.npz

Home replay of NeuLog GT for unchanged algorithm code:
    $env:NEULOG_REPLAY_FILE="D:\\...\\captures\\session_001.npz"
    python your_algorithm.py

Optional faster replay:
    python lab_capture_interface.py replay --input captures\\session_001.npz --speed 5
"""

from __future__ import annotations

import argparse
import json
import socket
import threading
import time
from pathlib import Path

import csiread
import numpy as np

try:
    from neulog_reader import NeuLogReader
    NEULOG_IMPORT_ERROR = None
except Exception as exc:
    NeuLogReader = None
    NEULOG_IMPORT_ERROR = exc


INTEL_NTX = 3
INTEL_NRX = 3
DEFAULT_UDP_HOST = "0.0.0.0"
DEFAULT_UDP_PORT = 10010


class CaptureRecorder:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.start_time = time.time()

        self.packet_blob = bytearray()
        self.packet_offsets = []
        self.packet_lengths = []
        self.packet_ts = []
        self.packet_msg_codes = []
        self.packet_rssi = []
        self.packet_noise = []
        self.packet_agc = []
        self.packet_perm = []

        self.gt_resp = []
        self.gt_pulse = []
        self.gt_ts = []

    def now_rel(self) -> float:
        return time.time() - self.start_time

    def record_csi_packet(
        self,
        raw_packet: bytes,
        rel_ts: float,
        msg_code: int,
        rssi_a: int | None,
        noise: int | None,
        agc: int | None,
        perm: np.ndarray | None,
    ) -> None:
        with self.lock:
            offset = len(self.packet_blob)
            self.packet_blob.extend(raw_packet)
            self.packet_offsets.append(offset)
            self.packet_lengths.append(len(raw_packet))
            self.packet_ts.append(float(rel_ts))
            self.packet_msg_codes.append(int(msg_code))
            self.packet_rssi.append(np.nan if rssi_a is None else float(rssi_a))
            self.packet_noise.append(np.nan if noise is None else float(noise))
            self.packet_agc.append(np.nan if agc is None else float(agc))
            if perm is None:
                self.packet_perm.append([-1, -1, -1])
            else:
                self.packet_perm.append([int(x) for x in np.asarray(perm).reshape(-1)[:3]])

    def record_gt(self, resp: float, pulse: float, rel_ts: float) -> None:
        with self.lock:
            self.gt_resp.append(float(resp))
            self.gt_pulse.append(float(pulse))
            self.gt_ts.append(float(rel_ts))

    def snapshot_counts(self) -> tuple[int, int]:
        with self.lock:
            return len(self.packet_ts), len(self.gt_ts)

    def save(self, output_path: str | Path, duration_limit: float | None = None) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with self.lock:
            packet_blob = np.frombuffer(bytes(self.packet_blob), dtype=np.uint8)
            packet_offsets = np.asarray(self.packet_offsets, dtype=np.int64)
            packet_lengths = np.asarray(self.packet_lengths, dtype=np.int32)
            packet_ts = np.asarray(self.packet_ts, dtype=np.float64)
            packet_msg_codes = np.asarray(self.packet_msg_codes, dtype=np.int32)
            packet_rssi = np.asarray(self.packet_rssi, dtype=np.float32)
            packet_noise = np.asarray(self.packet_noise, dtype=np.float32)
            packet_agc = np.asarray(self.packet_agc, dtype=np.float32)
            packet_perm = np.asarray(self.packet_perm, dtype=np.int16)

            gt_resp = np.asarray(self.gt_resp, dtype=np.float32)
            gt_pulse = np.asarray(self.gt_pulse, dtype=np.float32)
            gt_ts = np.asarray(self.gt_ts, dtype=np.float64)

        meta = {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_limit_sec": duration_limit,
            "packet_count": int(len(packet_ts)),
            "gt_count": int(len(gt_ts)),
            "intel_ntx": INTEL_NTX,
            "intel_nrx": INTEL_NRX,
            "udp_port": DEFAULT_UDP_PORT,
            "format": "lab_capture_interface_v1",
            "description": "Raw Intel CSI UDP payload capture with synchronized NeuLog GT.",
        }

        np.savez_compressed(
            output_path,
            packet_blob=packet_blob,
            packet_offsets=packet_offsets,
            packet_lengths=packet_lengths,
            packet_ts=packet_ts,
            packet_msg_codes=packet_msg_codes,
            packet_rssi=packet_rssi,
            packet_noise=packet_noise,
            packet_agc=packet_agc,
            packet_perm=packet_perm,
            gt_resp=gt_resp,
            gt_pulse=gt_pulse,
            gt_ts=gt_ts,
            meta=json.dumps(meta, ensure_ascii=True),
        )


class CsiRecordThread(threading.Thread):
    def __init__(self, recorder: CaptureRecorder, udp_host: str, udp_port: int) -> None:
        super().__init__(daemon=True)
        self.recorder = recorder
        self.address = (udp_host, udp_port)
        self.csidata = csiread.Intel(None, INTEL_NTX, INTEL_NRX)

    def run(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(self.address)
            sock.settimeout(0.5)

            count = 0
            last_report = time.time()
            last_count = 0
            print(f"[CSI] Recording on UDP {self.address[0]}:{self.address[1]}")

            while RUN_EVENT.is_set():
                try:
                    data, _ = sock.recvfrom(4096)
                except socket.timeout:
                    continue

                code = self.csidata.pmsg(data)
                if code != 0xBB:
                    continue

                rel_ts = self.recorder.now_rel()
                rssi_a = getattr(self.csidata, "rssi_a", [None])[0]
                noise = getattr(self.csidata, "noise", [None])[0]
                agc = getattr(self.csidata, "agc", [None])[0]
                perm = getattr(self.csidata, "perm", [None])[0]
                self.recorder.record_csi_packet(data, rel_ts, code, rssi_a, noise, agc, perm)
                count += 1

                now = time.time()
                if now - last_report >= 1.0:
                    rate = (count - last_count) / (now - last_report)
                    total_csi, total_gt = self.recorder.snapshot_counts()
                    print(
                        f"[CSI] {rate:.1f} packets/s | saved packets={total_csi} | saved GT={total_gt}"
                    )
                    last_report = now
                    last_count = count


class GtRecordThread(threading.Thread):
    def __init__(self, recorder: CaptureRecorder) -> None:
        super().__init__(daemon=True)
        self.recorder = recorder
        self.reader = None

    def run(self) -> None:
        if NeuLogReader is None:
            print(f"[NeuLog] Disabled: {NEULOG_IMPORT_ERROR}")
            return

        try:
            self.reader = NeuLogReader()
        except Exception as exc:
            print(f"[NeuLog] Disabled: cannot open device: {exc}")
            return

        while RUN_EVENT.is_set():
            try:
                resp, pulse = self.reader.read()
                self.recorder.record_gt(float(resp), float(pulse), self.recorder.now_rel())
            except Exception as exc:
                print(f"[NeuLog] Error: {exc}")
            time.sleep(0.05)


class PacketReplayer:
    def __init__(self, input_path: str | Path) -> None:
        data = np.load(input_path, allow_pickle=False)
        self.input_path = Path(input_path)
        self.packet_blob = data["packet_blob"]
        self.packet_offsets = data["packet_offsets"]
        self.packet_lengths = data["packet_lengths"]
        self.packet_ts = data["packet_ts"]
        self.meta = json.loads(str(data["meta"]))

    def replay(
        self,
        target_host: str,
        target_port: int,
        speed: float = 1.0,
        loop: bool = False,
        max_packets: int = 0,
    ) -> None:
        speed = max(float(speed), 1e-3)
        packet_total = len(self.packet_ts)
        blob_bytes = self.packet_blob.tobytes()

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            print(
                f"[Replay] Sending {packet_total} packets from {self.input_path.name} "
                f"to {target_host}:{target_port} at x{speed:.2f}"
            )

            loops = 0
            while True:
                start_real = time.time()
                first_rel = float(self.packet_ts[0]) if packet_total else 0.0

                for idx in range(packet_total):
                    if max_packets > 0 and idx >= max_packets:
                        print(f"[Replay] Stopped after max_packets={max_packets}")
                        return

                    target_elapsed = (float(self.packet_ts[idx]) - first_rel) / speed
                    wait = target_elapsed - (time.time() - start_real)
                    if wait > 0:
                        time.sleep(wait)

                    offset = int(self.packet_offsets[idx])
                    length = int(self.packet_lengths[idx])
                    payload = blob_bytes[offset : offset + length]
                    sock.sendto(payload, (target_host, target_port))

                    if (idx + 1) % 1000 == 0 or (idx + 1) == packet_total:
                        print(f"[Replay] sent {idx + 1}/{packet_total}")

                if not loop:
                    print("[Replay] Finished.")
                    return

                loops += 1
                print(f"[Replay] Looping capture again (loop #{loops})")


def inspect_capture(input_path: str | Path) -> None:
    data = np.load(input_path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    packet_ts = data["packet_ts"]
    gt_ts = data["gt_ts"]

    print(json.dumps(meta, indent=2, ensure_ascii=False))
    if len(packet_ts) > 1:
        packet_rate = 1.0 / np.median(np.diff(packet_ts))
        print(f"packet_rate_hz ~= {packet_rate:.3f}")
        print(f"packet_duration_sec = {float(packet_ts[-1] - packet_ts[0]):.3f}")
    if len(gt_ts) > 1:
        gt_rate = 1.0 / np.median(np.diff(gt_ts))
        print(f"gt_rate_hz ~= {gt_rate:.3f}")
        print(f"gt_duration_sec = {float(gt_ts[-1] - gt_ts[0]):.3f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)

    p_record = subparsers.add_parser("record")
    p_record.add_argument("--output", required=True)
    p_record.add_argument("--duration", type=float, default=0.0)
    p_record.add_argument("--udp-host", default=DEFAULT_UDP_HOST)
    p_record.add_argument("--udp-port", type=int, default=DEFAULT_UDP_PORT)
    p_record.add_argument("--disable-neulog", action="store_true")

    p_replay = subparsers.add_parser("replay")
    p_replay.add_argument("--input", required=True)
    p_replay.add_argument("--target-host", default="127.0.0.1")
    p_replay.add_argument("--target-port", type=int, default=DEFAULT_UDP_PORT)
    p_replay.add_argument("--speed", type=float, default=1.0)
    p_replay.add_argument("--loop", action="store_true")
    p_replay.add_argument("--max-packets", type=int, default=0)

    p_inspect = subparsers.add_parser("inspect")
    p_inspect.add_argument("--input", required=True)

    return parser.parse_args()


def run_record(args: argparse.Namespace) -> None:
    recorder = CaptureRecorder()
    workers = [CsiRecordThread(recorder, udp_host=args.udp_host, udp_port=args.udp_port)]
    if not args.disable_neulog:
        workers.append(GtRecordThread(recorder))

    for worker in workers:
        worker.start()

    output_path = Path(args.output).resolve()
    print(f"[Record] Output: {output_path}")
    if args.duration > 0:
        print(f"[Record] Duration: {args.duration:.1f} seconds")
    else:
        print("[Record] Running until Ctrl+C")

    start = time.time()
    try:
        while RUN_EVENT.is_set():
            if args.duration > 0 and (time.time() - start) >= args.duration:
                break
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("[Record] Stopping on Ctrl+C")

    RUN_EVENT.clear()
    for worker in workers:
        worker.join(timeout=1.5)

    recorder.save(output_path, duration_limit=args.duration or None)
    total_csi, total_gt = recorder.snapshot_counts()
    print(f"[Record] Saved packets={total_csi}, GT={total_gt}")
    print("[Record] Home replay CSI command:")
    print(f'  python lab_capture_interface.py replay --input "{output_path}"')
    print("[Record] Home replay NeuLog command in PowerShell:")
    print(f'  $env:NEULOG_REPLAY_FILE="{output_path}"')


def run_replay(args: argparse.Namespace) -> None:
    replayer = PacketReplayer(args.input)
    replayer.replay(
        target_host=args.target_host,
        target_port=args.target_port,
        speed=args.speed,
        loop=args.loop,
        max_packets=args.max_packets,
    )


def main() -> None:
    args = parse_args()
    if args.mode == "record":
        run_record(args)
    elif args.mode == "replay":
        run_replay(args)
    elif args.mode == "inspect":
        inspect_capture(args.input)


RUN_EVENT = threading.Event()
RUN_EVENT.set()


if __name__ == "__main__":
    main()
