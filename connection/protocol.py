"""Wire formats. Decodes IMU fields only.

Two packet families are understood, both little endian:

BWIM  (existing firmware, v1/v2)  orientation only: roll, pitch, yaw in degrees.
      The frames also carry bytes this application has no use for; the frame
      layout below addresses only the IMU offsets, so they are never decoded.
BWIO  (optional IMU-only firmware) roll, pitch, yaw, accelerometer, gyroscope.

USB framing (USBSTART): COBS(packet + CRC-16/CCITT-FALSE) followed by 0x00.
Wi-Fi: the bare packet in one UDP datagram.
"""
import binascii
import struct
from dataclasses import dataclass

import numpy as np

import config

HEADER_V1 = struct.Struct("<4sBBHI")
HEADER_V2 = struct.Struct("<4sBBHIIIIHH")


def _frame(names, formats, offsets, size):
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": size})


# id and timestamp of the *IMU* sample, then the three angles. Other byte ranges are skipped.
BWIM_V1_FRAME = _frame(["imu_id", "imu_ts", "rpy"], ["<u4", "<u4", ("<f4", 3)], [8, 12, 32], 48)
BWIM_V2_FRAME = _frame(["imu_id", "imu_ts", "rpy"], ["<u4", "<u8", ("<f4", 3)], [12, 16, 40], 56)
BWIO_FRAME = _frame(["imu_id", "imu_ts", "rpy", "acc", "gyro"],
                    ["<u4", "<u8", ("<f4", 3), ("<f4", 3), ("<f4", 3)], [0, 4, 12, 24, 36], 48)


@dataclass
class Packet:
    family: str                 # "BWIM" or "BWIO"
    sequence: int
    imu_id: np.ndarray          # (n,)
    imu_ts_us: np.ndarray       # (n,)
    values: np.ndarray          # (n, len(config.ALL_FIELDS)), NaN where the device has no such sensor


def parse_packet(data: bytes):
    """Return a Packet, or None when the bytes are not a well formed packet."""
    if len(data) < HEADER_V1.size:
        return None
    magic, version = data[:4], data[4]
    if magic == b"BWIM" and version == 1:
        header, dtype = HEADER_V1, BWIM_V1_FRAME
    elif magic == b"BWIM" and version == 2:
        header, dtype = HEADER_V2, BWIM_V2_FRAME
    elif magic == b"BWIO" and version == 1:
        header, dtype = HEADER_V2, BWIO_FRAME
    else:
        return None
    if len(data) < header.size:
        return None
    _, _, count, frame_size, sequence = header.unpack_from(data, 0)[:5]
    if count < 1 or frame_size != dtype.itemsize or len(data) != header.size + count * frame_size:
        return None
    frames = np.frombuffer(data, dtype=dtype, count=count, offset=header.size)
    values = np.full((count, len(config.ALL_FIELDS)), np.nan)
    values[:, 0:3] = frames["rpy"]
    if magic == b"BWIO":
        values[:, 3:6] = frames["acc"]
        values[:, 6:9] = frames["gyro"]
    return Packet(magic.decode(), int(sequence), frames["imu_id"].astype(np.int64),
                  frames["imu_ts"].astype(np.int64), values)


def crc16(data: bytes) -> int:
    return binascii.crc_hqx(data, 0xFFFF)


def cobs_encode(data: bytes) -> bytes:
    out = bytearray([0])
    code_index, code = 0, 1
    for byte in data:
        if byte:
            out.append(byte)
            code += 1
        if not byte or code == 0xFF:
            out[code_index] = code
            code_index, code = len(out), 1
            out.append(0)
    out[code_index] = code
    return bytes(out)


def cobs_decode(data: bytes):
    out = bytearray()
    i, n = 0, len(data)
    while i < n:
        code = data[i]
        end = i + code
        if code == 0 or end > n:
            return None
        out += data[i + 1:end]
        i = end
        if code < 0xFF and i < n:
            out.append(0)
    return bytes(out)


def encode_usb_frame(packet: bytes) -> bytes:
    return cobs_encode(packet + struct.pack("<H", crc16(packet))) + b"\x00"


class UsbDecoder:
    """Incremental splitter for the binary USB stream."""
    MAX_FRAME = 2048

    def __init__(self):
        self._tail = bytearray()
        self._synced = False      # the first chunk after opening usually starts mid-frame
        self.bad = 0
        self.info_line = ""

    def feed(self, chunk: bytes):
        parts = bytes(chunk).split(b"\x00")
        parts[0] = bytes(self._tail) + parts[0]
        self._tail = bytearray(parts.pop())
        if len(self._tail) > self.MAX_FRAME:
            self._tail.clear()
            self.bad += 1
        packets = []
        for frame in parts:
            first, self._synced = not self._synced, True
            if not frame:
                continue
            decoded = cobs_decode(frame) if len(frame) <= self.MAX_FRAME else None
            if decoded is not None and len(decoded) > 2:
                body = decoded[:-2]
                if struct.unpack("<H", decoded[-2:])[0] == crc16(body):
                    packet = parse_packet(body)
                    if packet is not None:
                        packets.append(packet)
                        continue
            start = frame.find(b"INFO|")
            if start >= 0:
                self.info_line = frame[start:].split(b"\n")[0].decode("ascii", "replace").strip()
                continue
            text = frame.strip()
            if text and all(32 <= b < 127 or b in (9, 10, 13) for b in text):
                continue          # boot messages and replies
            if not first:
                self.bad += 1
        return packets
