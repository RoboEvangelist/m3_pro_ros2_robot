"""Shared test utilities for gemma4_overlay unit and smoke tests."""
import contextlib, io, json, os, socket, struct, subprocess, sys, tempfile, zlib
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
OVERLAY_DIR = TESTS_DIR.parent
START_SCRIPT = OVERLAY_DIR / "start-gemma.sh"
if str(OVERLAY_DIR) not in sys.path:
    sys.path.insert(0, str(OVERLAY_DIR))

from gemma_client import GemmaClient, GemmaConfig  # noqa: E402


def make_solid_rect_png(w=320, h=240, fg=(235, 20, 20), bg=(0, 60, 220)) -> bytes:
    """Build a minimal 24-bit RGB PNG via stdlib zlib (no Pillow/OpenCV needed)."""
    rows = []
    for y in range(h):
        # Scanline filter byte 0 (None) followed by RGB pixels.
        row = bytearray([0])
        in_y = h // 4 <= y < (3 * h) // 4
        for x in range(w):
            row.extend(fg if (in_y and w // 4 <= x < (3 * w) // 4) else bg)
        rows.append(bytes(row))

    def chunk(tag, data):
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"".join(rows), 6)) + chunk(b"IEND", b"")


def free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _FakeResp(io.BytesIO):
    def __init__(self, status: int, body: bytes):
        super().__init__(body)
        self.status = status
    def __enter__(self): return self
    def __exit__(self, *args): return False


class RecordingTransport:
    """Fake urlopen callable recording requests and popping queued responses."""
    def __init__(self, *responses):
        # FIFO queue of (http_status, payload_dict) tuples or BaseException instances.
        self.responses = list(responses)
        self.calls = []

    def __call__(self, req, timeout=0):
        body = json.loads(req.data.decode("utf-8")) if getattr(req, "data", None) else None
        self.calls.append((req.full_url, req.get_method(), body, timeout))
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        status, payload = item
        raw = b"" if payload is None else json.dumps(payload).encode("utf-8")
        return _FakeResp(status, raw)


@contextlib.contextmanager
def running_gemma_server(extra_args=("--offline",), extra_env=None, on_event=None):
    port = free_local_port()
    env = dict(os.environ, **(extra_env or {}))
    cmd = [str(START_SCRIPT), "--host", "127.0.0.1", "--port", str(port), *extra_args]
    with tempfile.TemporaryFile(mode="w+") as log_f:
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        client = GemmaClient(GemmaConfig(base_url=f"http://127.0.0.1:{port}"), on_event=on_event)

        def _abort():
            if proc.poll() is not None:
                log_f.seek(0)
                return f"llama-server exited early ({proc.returncode}):\n{log_f.read()}"
            return None

        try:
            try:
                client.wait_until_ready(timeout_s=60.0, poll_interval_s=0.5, abort_check=_abort)
            except RuntimeError as exc:
                log_f.seek(0)
                raise RuntimeError(f"{exc}\n{log_f.read()}") from exc
            yield client, log_f
        finally:
            # Always terminate llama-server so failed smoke tests never leave VRAM pinned.
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
