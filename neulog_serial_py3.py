import serial
import time

# ---- NeuLog protocol constants ----
MAX_TYPE = chr(34)
MAX_ID = chr(9)
ACK = chr(11)

STX_4SAMP = chr(17)
STX_USB = chr(18)

USB_LEARN = chr(96)
WRITE_TO_EE = chr(45)
START_SAMPLE = chr(46)
STOP_SAMPLE = chr(47)
IN_READ = chr(49)
READ_PARAMETERS = chr(50)
READ_RAM = chr(53)
SEN_LIST = chr(71)
EXP_SAMPLES = chr(73)
EXP_TRIGGER = chr(74)
TX_4_EE = chr(78)
START_UPLOAD = chr(83)
STX = chr(85)
START_SAMPLE_GROUP = chr(86)
FINISH_UPLOAD = chr(88)


def bcd(byte_list):
    if byte_list == [255, 255, 255]:
        return "-"
    num = ""
    for i in byte_list:
        hi = i // 16
        lo = i % 16

        for t in (hi, lo):
            if t == 10:
                num += "."
            elif t == 11:
                num += "+"
            elif t == 12:
                num += "-"
            elif t == 13:
                num += " "
            else:
                num += str(t)
    return num.strip()


class Device(serial.Serial):
    def __init__(self, port: str):
        super().__init__(
            port=port,
            baudrate=115200,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_TWO,
            bytesize=serial.EIGHTBITS,
            timeout=1,
        )
        self.status = "connected"
        self.buf = bytearray()

    def send_bytes(self, s: bytes, checksum: bool = False):
        time.sleep(0.02)
        self.reset_input_buffer()
        self.reset_output_buffer()
        self.write(s)
        if checksum:
            self.write(bytes([sum(s) % 256]))

    def receive(self, n: int | None = None) -> bytes:
        time.sleep(0.02)
        waiting = self.in_waiting
        if n is None:
            n = waiting
        if waiting >= n and n > 0:
            return self.read(n)
        return b""

    def connect_device(self):
        try:
            if self.is_open:
                self.close()
            self.open()
        except Exception:
            pass

        time.sleep(0.2)
        self.reset_input_buffer()
        self.reset_output_buffer()

        # 发送握手
        self.write((STX + "NeuLog!").encode("latin1"))
        time.sleep(0.2)

        # 直接把当前缓冲区全读出来看
        waiting = self.in_waiting
        data = self.read(waiting) if waiting > 0 else b""

        print("Handshake raw:", data)

        # 只要收到过 OK-V，就认为握手成功
        if b"OK-V" in data:
            self.status = "connected"

            idx = data.find(b"OK-V")
            tail = data[idx + 4:]

            if len(tail) >= 3:
                ver = tail[:3]
                return ".".join(str(b) for b in ver)

            return "connected"

        # 即使没读到 OK-V，也先标记成 connected，后续命令能跑就说明串口可用
        self.status = "connected"
        return False

    def eeread(self, stype: int, sid: int, add: int):
        if self.status.startswith("running"):
            return False

        payload = bytes([
            ord(STX), stype, sid, ord(READ_PARAMETERS), 0, add, 0
        ])
        self.send_bytes(payload, checksum=True)

        t = self.receive()
        if not t or len(t) < 7:
            return False

        if t[0] != ord(STX) or t[1] != stype or t[2] != sid or t[3] != ord(READ_PARAMETERS):
            return False

        return list(t[4:7])

    def eewrite(self, stype: int, sid: int, add: int, val: int):
        if self.status.startswith("running"):
            return False

        payload = bytes([
            ord(STX), stype, sid, ord(WRITE_TO_EE), 0, add, val
        ])
        self.send_bytes(payload, checksum=True)

        t = self.receive()
        if not t or len(t) < 5:
            return False

        return (
            t[0] == ord(STX)
            and t[1] == stype
            and t[2] == sid
            and t[3] == ord(WRITE_TO_EE)
            and t[4] == ord(ACK)
        )

    def get_sensor_data(self, stype: int, sid: int):
        if self.status != "connected":
            return False

        payload = bytes([
            ord(STX), stype, sid, ord(IN_READ), 0, 0, 0
        ])
        self.send_bytes(payload, checksum=True)

        r = self.receive()
        if not r or len(r) < 8:
            return False
        if r[0] != ord(STX) or r[3] != ord(IN_READ):
            return False
        if r[-1] != sum(r[:-1]) % 256:
            return False

        return bcd(list(r[4:7]))
    
    def scan_start(self):
        if self.status != "connected":
            return False

        payload = bytes([
            ord(STX_USB), ord(USB_LEARN), ord(MAX_TYPE), ord(MAX_ID)
        ])
        self.send_bytes(payload, checksum=True)

        r = self.receive(4)
        if len(r) >= 3 and r[0] == ord(STX_USB) and r[1] == ord(USB_LEARN) and r[2] == ord(ACK):
            self.status = "scanning"
            return True
        return False

    def scan_read(self):
        if self.status != "scanning":
            return False

        sensors = []
        r = self.receive()
        while len(r) > 7:
            chunk, r = r[:8], r[8:]
            if chunk[0] != ord(STX):
                continue
            if chunk[-1] != sum(chunk[:-1]) % 256:
                continue

            stype, sid = chunk[1], chunk[2]
            sver = ".".join(str(i) for i in chunk[4:7])
            sensors.append((stype, sid, sver))
        return sensors

    def scan_stop(self):
        if self.status != "scanning":
            return False

        self.send_bytes(bytes([ord(STX_USB)]))
        self.receive()
        self.status = "connected"
        return True