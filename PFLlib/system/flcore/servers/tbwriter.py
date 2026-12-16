"""Minimal TensorBoard scalar writer.

The training container has a 2GB memory cap; importing the full tensorboard
package alongside torch pushes the run over that limit. This module writes
TFRecord-encoded Event protos directly with the standard library only.
"""

import os
import socket
import struct
import time

_POLY = 0x82F63B78
_CRC_TABLE = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ _POLY if _c & 1 else _c >> 1
    _CRC_TABLE.append(_c)


def _crc32c(data):
    crc = 0xFFFFFFFF
    for b in data:
        crc = _CRC_TABLE[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _masked_crc(data):
    crc = _crc32c(data)
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _tag(field, wire):
    return _varint((field << 3) | wire)


def _encode_value(tag, value):
    raw_tag = tag.encode("utf-8")
    body = _tag(1, 2) + _varint(len(raw_tag)) + raw_tag
    body += _tag(2, 5) + struct.pack("<f", float(value))
    return _tag(1, 2) + _varint(len(body)) + body


def _encode_summary(values):
    # Summary.value is a repeated field; each entry is already field-1 wrapped.
    return b"".join(_encode_value(tag, value) for tag, value in values)


def _encode_event(wall_time, step, summary):
    return (
        _tag(1, 1) + struct.pack("<d", wall_time)
        + _tag(2, 0) + _varint(int(step))
        + _tag(5, 2) + _varint(len(summary)) + summary
    )


class TBWriter:
    """Append-only scalar writer compatible with TensorBoard's event reader."""

    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        name = (
            f"events.out.tfevents.{int(time.time())}."
            f"{socket.gethostname()}.{os.getpid()}.0"
        )
        self.path = os.path.join(log_dir, name)
        self._file = open(self.path, "wb")

    def add_scalar(self, tag, value, step):
        summary = _encode_summary([(tag, value)])
        data = _encode_event(time.time(), step, summary)
        header = struct.pack("<Q", len(data))
        self._file.write(header)
        self._file.write(struct.pack("<I", _masked_crc(header)))
        self._file.write(data)
        self._file.write(struct.pack("<I", _masked_crc(data)))
        self._file.flush()

    def close(self):
        if not self._file.closed:
            self._file.close()
