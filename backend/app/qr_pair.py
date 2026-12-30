"""QR-based phone camera pairing for direct web testing.

Provides:
- Pure-Python ISO/IEC 18004 QR Code SVG generator (byte mode, ECC-L, versions 1-6)
  with zero external dependencies so it works identically in local edge mode and
  on Cloud Run Starter Tier (--no-build).
- Thread-safe in-memory pairing store for short-lived phone camera sessions.
- LAN IP helper so scanning a QR code generated on localhost reaches the host.
"""

from __future__ import annotations

import secrets
import socket
import threading
import time
from datetime import datetime, timezone
from typing import Any

MAX_FRAME_BYTES = 2 * 1024 * 1024  # 2 MB safety cap per uploaded JPEG frame
DEFAULT_TTL_SECONDS = 900  # 15 minutes


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _detect_lan_ip() -> str | None:
    """Return the host's primary LAN IPv4 address without sending network traffic."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        return None
    finally:
        sock.close()
    return None


def resolve_pair_base_url(scheme: str, host: str) -> str:
    """Build a phone-reachable base URL, replacing localhost with LAN IP when possible."""
    clean_scheme = (scheme or "http").split(",")[0].strip().lower()
    if clean_scheme not in {"http", "https"}:
        clean_scheme = "http"
    clean_host = (host or "127.0.0.1:8000").split(",")[0].strip()

    hostname = clean_host
    port = ""
    if ":" in clean_host and not clean_host.startswith("["):
        hostname, port = clean_host.rsplit(":", 1)

    if hostname in {"localhost", "127.0.0.1", "0.0.0.0"}:
        lan_ip = _detect_lan_ip()
        if lan_ip:
            clean_host = f"{lan_ip}:{port}" if port else lan_ip

    return f"{clean_scheme}://{clean_host}"


def is_jpeg_bytes(data: bytes) -> bool:
    """Basic JPEG magic-byte verification."""
    return len(data) >= 4 and data[0] == 0xFF and data[1] == 0xD8 and data[2] == 0xFF


# ---------------------------------------------------------------------------
# Pure-Python QR Code encoder (ISO/IEC 18004, Byte Mode, ECC Level L, V1-V6)
# ---------------------------------------------------------------------------

# (version, total_data_codewords, ec_codewords_per_block, num_blocks, alignment_centers)
_QR_VERSIONS: list[tuple[int, int, int, int, list[int]]] = [
    (1, 19, 7, 1, []),
    (2, 34, 10, 1, [6, 18]),
    (3, 55, 15, 1, [6, 22]),
    (4, 80, 20, 1, [6, 26]),
    (5, 108, 26, 1, [6, 30]),
    (6, 136, 18, 2, [6, 34]),
]

# GF(256) log / exp tables with primitive polynomial 0x11D
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator(degree: int) -> list[int]:
    poly = [1]
    for i in range(degree):
        root = _GF_EXP[i]
        nxt = [0] * (len(poly) + 1)
        for j, coef in enumerate(poly):
            nxt[j] ^= coef
            nxt[j + 1] ^= _gf_mul(coef, root)
        poly = nxt
    return poly


def _rs_encode(data: list[int], ec_len: int) -> list[int]:
    gen = _rs_generator(ec_len)
    rem = [0] * ec_len
    for byte in data:
        factor = byte ^ rem[0]
        rem = rem[1:] + [0]
        if factor != 0:
            for i in range(ec_len):
                rem[i] ^= _gf_mul(gen[i + 1], factor)
    return rem


def _select_version(byte_len: int) -> tuple[int, int, int, int, list[int]]:
    # Byte mode header (4 bits) + count (8 bits for V1-V9) = 12 bits -> 2 bytes overhead
    for spec in _QR_VERSIONS:
        ver, data_cw, _, _, _ = spec
        max_payload = data_cw - 2
        if byte_len <= max_payload:
            return spec
    raise ValueError(f"URL too long for QR code ({byte_len} bytes; max 134)")


def _encode_data_codewords(payload: bytes, data_cw: int) -> list[int]:
    bits: list[int] = []

    def push(val: int, count: int) -> None:
        for i in range(count - 1, -1, -1):
            bits.append((val >> i) & 1)

    push(0b0100, 4)  # Byte mode indicator
    push(len(payload), 8)  # Character count (V1-V9 byte mode)
    for b in payload:
        push(b, 8)

    total_bits = data_cw * 8
    terminator = min(4, total_bits - len(bits))
    push(0, terminator)
    while len(bits) % 8 != 0:
        bits.append(0)

    out = []
    for i in range(0, len(bits), 8):
        byte = 0
        for j in range(8):
            byte = (byte << 1) | bits[i + j]
        out.append(byte)

    pad_bytes = (0xEC, 0x11)
    idx = 0
    while len(out) < data_cw:
        out.append(pad_bytes[idx % 2])
        idx += 1
    return out


def _interleave_blocks(data: list[int], ec_len: int, num_blocks: int) -> list[int]:
    block_size = len(data) // num_blocks
    data_blocks: list[list[int]] = []
    ec_blocks: list[list[int]] = []
    for i in range(num_blocks):
        chunk = data[i * block_size:(i + 1) * block_size]
        data_blocks.append(chunk)
        ec_blocks.append(_rs_encode(chunk, ec_len))

    result: list[int] = []
    for i in range(block_size):
        for blk in data_blocks:
            result.append(blk[i])
    for i in range(ec_len):
        for blk in ec_blocks:
            result.append(blk[i])
    return result


def _format_bits_l(mask_id: int) -> int:
    # ECC Level L = 0b01
    data = (0b01 << 3) | (mask_id & 0b111)
    rem = data << 10
    gen = 0b10100110111
    for i in range(4, -1, -1):
        if rem & (1 << (i + 10)):
            rem ^= gen << i
    return ((data << 10) | rem) ^ 0b101010000010010


def _build_qr_matrix(text: str) -> list[list[bool]]:
    payload = text.encode("utf-8")
    ver, data_cw, ec_cw, num_blocks, align = _select_version(len(payload))
    size = 17 + 4 * ver

    data = _encode_data_codewords(payload, data_cw)
    codewords = _interleave_blocks(data, ec_cw, num_blocks)

    modules: list[list[bool]] = [[False] * size for _ in range(size)]
    is_func: list[list[bool]] = [[False] * size for _ in range(size)]

    def set_func(x: int, y: int, val: bool) -> None:
        if 0 <= x < size and 0 <= y < size:
            modules[y][x] = val
            is_func[y][x] = True

    def place_finder(ox: int, oy: int) -> None:
        for dy in range(-1, 8):
            for dx in range(-1, 8):
                x, y = ox + dx, oy + dy
                if not (0 <= x < size and 0 <= y < size):
                    continue
                if 0 <= dx <= 6 and 0 <= dy <= 6:
                    dark = (
                        dx in (0, 6)
                        or dy in (0, 6)
                        or (2 <= dx <= 4 and 2 <= dy <= 4)
                    )
                else:
                    dark = False
                set_func(x, y, dark)

    place_finder(0, 0)
    place_finder(size - 7, 0)
    place_finder(0, size - 7)

    # Timing patterns
    for i in range(8, size - 8):
        val = (i % 2) == 0
        set_func(i, 6, val)
        set_func(6, i, val)

    # Alignment patterns
    for cy in align:
        for cx in align:
            if is_func[cy][cx]:
                continue
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    dark = max(abs(dx), abs(dy)) in (0, 2)
                    set_func(cx + dx, cy + dy, dark)

    # Dark module
    set_func(8, 4 * ver + 9, True)

    # Reserve format info areas
    for i in range(9):
        if not is_func[8][i]:
            set_func(i, 8, False)
        if not is_func[i][8]:
            set_func(8, i, False)
    for i in range(8):
        set_func(size - 1 - i, 8, False)
        set_func(8, size - 1 - i, False)

    # Place data bits in zig-zag order
    bit_stream: list[int] = []
    for cw in codewords:
        for b in range(7, -1, -1):
            bit_stream.append((cw >> b) & 1)

    bit_idx = 0
    upward = True
    x = size - 1
    while x > 0:
        if x == 6:
            x -= 1
        y_range = range(size - 1, -1, -1) if upward else range(size)
        for y in y_range:
            for dx in (0, -1):
                cx = x + dx
                if not is_func[y][cx]:
                    val = bit_stream[bit_idx] if bit_idx < len(bit_stream) else 0
                    bit_idx += 1
                    modules[y][cx] = bool(val)
        upward = not upward
        x -= 2

    # Choose best mask (evaluate simple penalty on masks 0..7)
    def mask_cond(mask_id: int, r: int, c: int) -> bool:
        if mask_id == 0:
            return (r + c) % 2 == 0
        if mask_id == 1:
            return r % 2 == 0
        if mask_id == 2:
            return c % 3 == 0
        if mask_id == 3:
            return (r + c) % 3 == 0
        if mask_id == 4:
            return (r // 2 + c // 3) % 2 == 0
        if mask_id == 5:
            return ((r * c) % 2 + (r * c) % 3) == 0
        if mask_id == 6:
            return ((r * c) % 2 + (r * c) % 3) % 2 == 0
        return ((r + c) % 2 + (r * c) % 3) % 2 == 0

    def apply_format(mat: list[list[bool]], mask_id: int) -> None:
        fmt = _format_bits_l(mask_id)
        # Copy 1: around top-left finder (MSB bit 14 -> LSB bit 0)
        for i in range(6):
            mat[8][i] = bool((fmt >> (14 - i)) & 1)
        mat[8][7] = bool((fmt >> 8) & 1)
        mat[8][8] = bool((fmt >> 7) & 1)
        mat[7][8] = bool((fmt >> 6) & 1)
        for i in range(6):
            mat[5 - i][8] = bool((fmt >> (5 - i)) & 1)
        # Copy 2: bottom-left vertical (bits 14..8) + dark module + top-right horizontal (bits 7..0)
        for i in range(7):
            mat[size - 1 - i][8] = bool((fmt >> (14 - i)) & 1)
        mat[size - 8][8] = True  # ISO/IEC 18004 dark module at (x=8, y=4*ver+9)
        for i in range(8):
            mat[8][size - 8 + i] = bool((fmt >> (7 - i)) & 1)

    def penalty(mat: list[list[bool]]) -> int:
        score = 0
        for r in range(size):
            run = 1
            for c in range(1, size):
                if mat[r][c] == mat[r][c - 1]:
                    run += 1
                    if run == 5:
                        score += 3
                    elif run > 5:
                        score += 1
                else:
                    run = 1
        for c in range(size):
            run = 1
            for r in range(1, size):
                if mat[r][c] == mat[r - 1][c]:
                    run += 1
                    if run == 5:
                        score += 3
                    elif run > 5:
                        score += 1
                else:
                    run = 1
        dark_count = sum(1 for r in range(size) for c in range(size) if mat[r][c])
        pct = abs((dark_count * 100) // (size * size) - 50)
        score += (pct // 5) * 10
        return score

    best_mat = None
    best_score = 10**9
    for mid in range(8):
        cand = [row[:] for row in modules]
        for r in range(size):
            for c in range(size):
                if not is_func[r][c] and mask_cond(mid, r, c):
                    cand[r][c] = not cand[r][c]
        apply_format(cand, mid)
        sc = penalty(cand)
        if sc < best_score:
            best_score = sc
            best_mat = cand

    return best_mat if best_mat is not None else modules


def make_qr_svg(data: str, quiet_zone: int = 3, fg: str = "#1f241c", bg: str = "#ffffff") -> str:
    """Render a crisp, scannable QR code as an inline SVG string."""
    matrix = _build_qr_matrix(data)
    size = len(matrix)
    total = size + quiet_zone * 2
    rects: list[str] = []
    for y, row in enumerate(matrix):
        for x, dark in enumerate(row):
            if dark:
                rects.append(f"M{x + quiet_zone},{y + quiet_zone}h1v1h-1z")
    path_d = "".join(rects)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" '
        f'shape-rendering="crispEdges" role="img" aria-label="Phone pairing QR code">'
        f'<rect width="{total}" height="{total}" fill="{bg}" rx="1.2"/>'
        f'<path d="{path_d}" fill="{fg}"/>'
        f"</svg>"
    )


# ---------------------------------------------------------------------------
# Thread-safe QR Pairing Session Store
# ---------------------------------------------------------------------------

class QRPairStore:
    """Stores active QR phone-camera pairing sessions and their latest frames."""

    def __init__(self, ttl_seconds: int = DEFAULT_TTL_SECONDS):
        self._ttl_seconds = max(60, int(ttl_seconds))
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._camera_to_token: dict[str, str] = {}

    def _prune_locked(self, now: float) -> None:
        expired = [
            tok for tok, sess in self._sessions.items()
            if sess["expires_at"] < now and not sess.get("camera_id_bound")
        ]
        for tok in expired:
            self._sessions.pop(tok, None)

    def _public(self, sess: dict[str, Any], now: float) -> dict[str, Any]:
        return {
            "token": sess["token"],
            "name": sess["name"],
            "camera_id": sess["camera_id"],
            "status": sess["status"],
            "pair_url": sess["pair_url"],
            "rtsp_url": sess["rtsp_url"],
            "frame_count": sess["frame_count"],
            "resolution": sess["resolution"],
            "last_frame_utc": sess["last_frame_utc"],
            "has_frame": sess["latest_frame_jpeg"] is not None,
            "bound_camera_id": sess["camera_id_bound"],
            "created_utc": sess["created_utc"],
            "expires_in_seconds": max(0, int(sess["expires_at"] - now)),
        }

    def create_session(self, base_url: str, name: str = "", camera_id: str = "") -> dict[str, Any]:
        now = time.monotonic()
        token = secrets.token_urlsafe(8).replace("-", "").replace("_", "")[:10]
        pair_url = f"{base_url.rstrip('/')}/mobile-cam/{token}"
        sess: dict[str, Any] = {
            "token": token,
            "name": str(name or "").strip()[:80],
            "camera_id": str(camera_id or "").strip()[:80],
            "pair_url": pair_url,
            "status": "waiting",
            "rtsp_url": None,
            "latest_frame_jpeg": None,
            "frame_count": 0,
            "resolution": None,
            "last_frame_utc": None,
            "camera_id_bound": None,
            "created_utc": _utc_now(),
            "expires_at": now + self._ttl_seconds,
        }
        with self._lock:
            self._prune_locked(now)
            self._sessions[token] = sess
            public = self._public(sess, now)
        public["qr_svg"] = make_qr_svg(pair_url)
        return public

    def get_session(self, token: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            sess = self._sessions.get(token)
            if sess is None:
                return None
            return self._public(sess, now)

    def push_frame(self, token: str, jpeg_bytes: bytes, width: int = 0, height: int = 0) -> dict[str, Any] | None:
        if not is_jpeg_bytes(jpeg_bytes):
            raise ValueError("Uploaded frame must be a valid JPEG image")
        if len(jpeg_bytes) > MAX_FRAME_BYTES:
            raise ValueError("Frame exceeds maximum size (2 MB)")
        now = time.monotonic()
        with self._lock:
            sess = self._sessions.get(token)
            if sess is None:
                return None
            sess["latest_frame_jpeg"] = jpeg_bytes
            sess["frame_count"] += 1
            sess["last_frame_utc"] = _utc_now()
            sess["status"] = "streaming"
            sess["expires_at"] = max(sess["expires_at"], now + self._ttl_seconds)
            if width > 0 and height > 0:
                sess["resolution"] = f"{int(width)}x{int(height)}"
            return self._public(sess, now)

    def set_stream_url(self, token: str, stream_url: str) -> dict[str, Any] | None:
        cleaned = str(stream_url or "").strip()
        lower = cleaned.lower()
        if not lower.startswith(("rtsp://", "rtsps://", "http://", "https://")):
            raise ValueError("Stream URL must start with rtsp://, rtsps://, http://, or https://")
        if any(blocked in lower for blocked in ("169.254.169.254", "metadata.google.internal")):
            raise ValueError("Stream URL host is not permitted")
        now = time.monotonic()
        with self._lock:
            sess = self._sessions.get(token)
            if sess is None:
                return None
            sess["rtsp_url"] = cleaned
            if sess["status"] == "waiting":
                sess["status"] = "url_received"
            return self._public(sess, now)

    def bind_camera(self, token: str, camera_id: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            sess = self._sessions.get(token)
            if sess is None:
                return None
            sess["camera_id_bound"] = camera_id
            sess["expires_at"] = max(sess["expires_at"], now + 86400)
            self._camera_to_token[camera_id] = token
            return self._public(sess, now)

    def get_latest_frame(self, token: str) -> bytes | None:
        with self._lock:
            sess = self._sessions.get(token)
            if sess is None:
                return None
            return sess["latest_frame_jpeg"]

    def get_frame_by_camera(self, camera_id: str) -> bytes | None:
        with self._lock:
            token = self._camera_to_token.get(camera_id)
            if not token:
                return None
            sess = self._sessions.get(token)
            if sess is None:
                return None
            return sess["latest_frame_jpeg"]

    def get_status_by_camera(self, camera_id: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            token = self._camera_to_token.get(camera_id)
            if not token:
                return None
            sess = self._sessions.get(token)
            if sess is None:
                return None
            return self._public(sess, now)


qr_pair_store = QRPairStore()
