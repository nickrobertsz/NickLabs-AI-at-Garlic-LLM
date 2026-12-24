"""NLS1 TCP stage framing and synchronous hub relay. One connection owns one stage."""

import json
import math
import socket
import struct
from threading import Lock

HEADER = struct.Struct("!4sBBBBQIIIIf")
HEALTH, RUN, CANCEL, OK, ERROR = range(1, 6)
HALF, SINGLE = 1, 2
MAX_ROWS = 32
MAX_BYTES = MAX_ROWS * 65536 * 4


def read_exact(sock, n):
    data = bytearray(n)
    view = memoryview(data)
    while view:
        count = sock.recv_into(view)
        if not count:
            raise EOFError("stage disconnected")
        view = view[count:]
    return data


def send(sock, op, dtype=0, seq=0, pos=0, rows=0, seed=0, temp=0.0, data=b""):
    header = HEADER.pack(b"NLS1", 1, op, dtype, 0, seq, pos, rows, len(data), seed, temp)
    sock.sendall(header + data)


def receive(sock):
    magic, version, op, dtype, flags, seq, pos, rows, size, seed, temp = HEADER.unpack(
        read_exact(sock, HEADER.size)
    )
    if magic != b"NLS1" or version != 1 or flags or size > MAX_BYTES or rows > MAX_ROWS:
        raise ValueError("invalid NLS1 frame")
    return op, dtype, seq, pos, rows, seed, temp, read_exact(sock, size)


def serve(sock, info, run, reset):
    """Serve one exclusive connection. run receives wire bytes and returns wire bytes."""
    owner, cursor = None, 0
    try:
        while True:
            op, dtype, seq, pos, rows, seed, temp, data = receive(sock)
            if op == HEALTH and not any((dtype, seq, pos, rows, seed, temp, data)):
                result = json.dumps(dict(info, seq=owner, pos=cursor)).encode()
            elif op == CANCEL and seq == owner and not any((dtype, pos, rows, seed, temp, data)):
                reset()
                owner, cursor, result = None, 0, b""
            elif op == RUN and seq and owner in (None, seq) and pos == cursor:
                width = 4 if info["l0"] == 0 else info["hidden"] * (2 if dtype == HALF else 4)
                if (
                    dtype not in (HALF, SINGLE)
                    or not rows
                    or rows * width != len(data)
                    or pos + rows > info["ctx"]
                    or not math.isfinite(temp)
                    or temp < 0
                ):
                    raise ValueError("invalid stage input")
                result = run(dtype, pos, rows, seed, temp, data)
                owner, cursor = seq, cursor + rows
            else:
                raise ValueError("unexpected command, sequence or position")
            send(sock, OK, dtype, seq, pos, rows, data=result)
    except EOFError:
        pass
    except ValueError as exc:
        send(sock, ERROR, data=str(exc).encode()[:256])
    finally:
        reset()
        sock.close()


class Chain:
    """Connected stages in layer order. A transport failure invalidates the chain."""

    def __init__(self, endpoints, timeout=30):
        self.sockets = []
        self.info = []
        self.lock = Lock()
        try:
            for address in endpoints:
                sock = socket.create_connection(address, timeout)
                self.sockets.append(sock)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                send(sock, HEALTH)
                info = json.loads(self.reply(sock, 0, 0, 0, 0))
                prev = self.info[-1] if self.info else None
                if (
                    info["l0"] != (prev["l1"] if prev else 0)
                    or not info["l0"] < info["l1"] <= info["layers"]
                    or info["seq"] is not None
                    or info["pos"] != 0
                    or prev
                    and any(info[k] != prev[k] for k in ("model", "layers", "hidden"))
                ):
                    raise ValueError("incompatible stage")
                self.info.append(info)
            if not self.info or self.info[-1]["l1"] != self.info[-1]["layers"]:
                raise ValueError("incomplete chain")
        except Exception:
            self.close()
            raise

    @staticmethod
    def reply(sock, dtype, seq, pos, rows):
        op, dt, sid, start, n, seed, temp, data = receive(sock)
        if (op, dt, sid, start, n, seed, temp) != (OK, dtype, seq, pos, rows, 0, 0):
            raise ValueError("stage rejected request or mismatched reply")
        return data

    def run(self, seq, pos, tokens, seed=0, temperature=0.0, dtype=HALF):
        rows = len(tokens)
        if not 1 <= rows <= MAX_ROWS:
            raise ValueError("chunk must contain 1..32 tokens")
        data = struct.pack(f"<{rows}I", *tokens)
        with self.lock:
            try:
                for info, sock in zip(self.info, self.sockets):
                    send(sock, RUN, dtype, seq, pos, rows, seed, temperature, data)
                    data = self.reply(sock, dtype, seq, pos, rows)
                    width = 2 if dtype == HALF else 4
                    size = 4 if info["l1"] == info["layers"] else rows * info["hidden"] * width
                    if len(data) != size:
                        raise ValueError("stage returned wrong payload size")
                return struct.unpack("<I", data)[0]
            except Exception:
                self.close()
                raise

    def cancel(self, seq):
        with self.lock:
            try:
                for sock in self.sockets:
                    send(sock, CANCEL, seq=seq)
                    if self.reply(sock, 0, seq, 0, 0):
                        raise ValueError("unexpected cancel payload")
            except Exception:
                self.close()
                raise

    def close(self):
        for sock in self.sockets:
            sock.close()
