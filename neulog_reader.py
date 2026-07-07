import os
import time

import numpy as np

from neulog_serial_py3 import Device

PORT = "COM7"

PULSE_TYPE = 8
PULSE_ID = 2

RESP_TYPE = 36
RESP_ID = 1


class NeuLogReader:
    def __init__(self):
        self.source_file = os.environ.get("NEULOG_SOURCE_FILE", "").strip()
        self.source_speed = float(os.environ.get("NEULOG_SOURCE_SPEED", "1.0") or "1.0")
        self.source_loop = os.environ.get("NEULOG_SOURCE_LOOP", "0").strip() in {"1", "true", "True"}

        self.d = None
        self.source_index = 0
        self.source_start_real = None
        self.gt_ts = None
        self.gt_resp = None
        self.gt_pulse = None

        if self.source_file:
            self._load_source_file(self.source_file)
            self.source_start_real = time.time()
            print(f"NeuLog file source: {self.source_file}")
            return

        self.d = Device(PORT)
        print("Connect:", self.d.connect_device())
        self.d.status = "connected"

    def _load_source_file(self, source_file):
        data = np.load(source_file, allow_pickle=False)
        self.gt_ts = np.asarray(data["gt_ts"], dtype=float)
        self.gt_resp = np.asarray(data["gt_resp"], dtype=float)
        self.gt_pulse = np.asarray(data["gt_pulse"], dtype=float)
        if len(self.gt_ts) == 0:
            raise RuntimeError(f"No GT samples found in source file: {source_file}")

    def read(self):
        if self.source_file:
            return self._read_source()

        resp = self.d.get_sensor_data(RESP_TYPE, RESP_ID)
        pulse = self.d.get_sensor_data(PULSE_TYPE, PULSE_ID)
        return float(resp), float(pulse)

    def _read_source(self):
        assert self.gt_ts is not None
        assert self.gt_resp is not None
        assert self.gt_pulse is not None
        assert self.source_start_real is not None

        elapsed_capture = (time.time() - self.source_start_real) * max(self.source_speed, 1e-6)

        while self.source_index + 1 < len(self.gt_ts) and self.gt_ts[self.source_index + 1] <= elapsed_capture:
            self.source_index += 1

        if self.source_index >= len(self.gt_ts) - 1 and self.source_loop:
            self.source_index = 0
            self.source_start_real = time.time()
            elapsed_capture = 0.0

        idx = min(self.source_index, len(self.gt_ts) - 1)
        return float(self.gt_resp[idx]), float(self.gt_pulse[idx])
