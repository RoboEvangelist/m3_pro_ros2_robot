"""Shared, observable, validatable client for the local llama.cpp Gemma server."""
from __future__ import annotations

import argparse, base64, json, os, sys, time, uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional, Union
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from overlay_config import DEFAULT_CLIENT_BASE_URL, load_gemma_yaml  # noqa: E402

_CLIENT_CFG = load_gemma_yaml()["client"]
_ENDPOINTS = _CLIENT_CFG["endpoints"]


def resolve_cli_base_url(
    base_url: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
) -> Optional[str]:
    """Build a server base URL from CLI flags, or return None if omitted."""
    if base_url is not None:
        return base_url
    if host is not None or port is not None:
        parsed = urlparse(DEFAULT_CLIENT_BASE_URL)
        return f"{parsed.scheme}://{host or parsed.hostname}:{parsed.port if port is None else port}"
    return None

EventSink = Optional[Callable[[dict], None]]
_MIME_BY_SIG = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"))
_MIME_BY_EXT = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def _infer_mime(path: Path, data: bytes) -> str:
    # Prefer header magic bytes over file extension because temp/camera files can be misnamed.
    for sig, mime in _MIME_BY_SIG:
        if data.startswith(sig):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return _MIME_BY_EXT.get(path.suffix.lower(), "image/png")


def _http_err(exc: Exception, label: str) -> RuntimeError:
    if isinstance(exc, HTTPError):
        return RuntimeError(f"{label} HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')}")
    return RuntimeError(f"Gemma unreachable: {exc}")

@dataclass
class GemmaConfig:
    """Validated configuration for connecting to a local llama.cpp Gemma server."""
    base_url: str = DEFAULT_CLIENT_BASE_URL
    model: str = str(_CLIENT_CFG["model"])
    timeout_s: float = float(_CLIENT_CFG["timeout_s"])
    temperature: float = float(_CLIENT_CFG["temperature"])
    max_tokens: int = int(_CLIENT_CFG["max_tokens"])
    health_timeout_s: float = float(_CLIENT_CFG["health_timeout_s"])
    models_timeout_s: float = float(_CLIENT_CFG["models_timeout_s"])
    startup_timeout_s: float = float(_CLIENT_CFG["startup_timeout_s"])
    poll_interval_s: float = float(_CLIENT_CFG["poll_interval_s"])
    health_path: str = str(_ENDPOINTS["health"])
    models_path: str = str(_ENDPOINTS["models"])
    chat_path: str = str(_ENDPOINTS["chat"])
    def __post_init__(self) -> None:
        self.health_path = "/" + self.health_path.strip().lstrip("/") if self.health_path.strip() else ""
        self.models_path = "/" + self.models_path.strip().lstrip("/") if self.models_path.strip() else ""
        self.chat_path = "/" + self.chat_path.strip().lstrip("/") if self.chat_path.strip() else ""
        url = self.base_url.strip().rstrip("/")
        # Allow callers to pass either root base URL or full chat completions URL.
        if self.chat_path and url.endswith(self.chat_path):
            url = url[: -len(self.chat_path)]
        self.base_url = url
        self.model = self.model.strip()
    @classmethod
    def from_env(
        cls,
        environ: Optional[Mapping[str, str]] = None,
        config_path: Optional[Union[str, Path]] = None,
        *,
        base_url: Optional[str] = None,
    ) -> "GemmaConfig":
        env = os.environ if environ is None else environ
        c = load_gemma_yaml(config_path=config_path, environ=env)["client"]
        ep = c["endpoints"]
        resolved_url = base_url if base_url is not None else (env["GEMMA_API_URL"] if "GEMMA_API_URL" in env else DEFAULT_CLIENT_BASE_URL)
        return cls(
            base_url=resolved_url,
            model=env["GEMMA_MODEL"] if "GEMMA_MODEL" in env else str(c["model"]),
            timeout_s=float(c["timeout_s"]), temperature=float(c["temperature"]), max_tokens=int(c["max_tokens"]),
            health_timeout_s=float(c["health_timeout_s"]), models_timeout_s=float(c["models_timeout_s"]),
            startup_timeout_s=float(c["startup_timeout_s"]), poll_interval_s=float(c["poll_interval_s"]),
            health_path=str(ep["health"]), models_path=str(ep["models"]), chat_path=str(ep["chat"]),
        )
    def validate(self) -> "GemmaConfig":
        p = urlparse(self.base_url)
        if p.scheme not in ("http", "https") or not p.netloc:
            raise ValueError(f"Invalid Gemma base_url: {self.base_url!r}")
        if not self.model:
            raise ValueError("Gemma model must be non-empty")
        if self.timeout_s <= 0 or self.health_timeout_s <= 0 or self.models_timeout_s <= 0 or self.startup_timeout_s <= 0 or self.poll_interval_s <= 0:
            raise ValueError("All timeout and poll_interval settings must be > 0")
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be > 0, got {self.max_tokens}")
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError(f"temperature must be in [0, 2], got {self.temperature}")
        for name, ep in (("health_path", self.health_path), ("models_path", self.models_path), ("chat_path", self.chat_path)):
            if not ep or not ep.startswith("/"):
                raise ValueError(f"{name} must start with '/', got {ep!r}")
        return self

    @property
    def health_url(self) -> str:
        return f"{self.base_url}{self.health_path}"

    @property
    def models_url(self) -> str:
        return f"{self.base_url}{self.models_path}"

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}{self.chat_path}"

@dataclass
class GemmaResult:
    """Structured chat completion output and llama.cpp performance metrics."""
    text: str
    trace_id: str
    elapsed_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_per_second: float = 0.0
    predicted_per_second: float = 0.0
    def to_metrics(self) -> dict:
        return {"trace_id": self.trace_id, "elapsed_s": round(self.elapsed_s, 3), "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "prompt_per_second": round(self.prompt_per_second, 2),
                "predicted_per_second": round(self.predicted_per_second, 2)}


class GemmaClient:
    """HTTP client for llama-server with config/response validation and event tracing."""

    def __init__(self, config: Optional[GemmaConfig] = None, *, transport=urlopen, on_event: EventSink = None) -> None:
        self.config = (config or GemmaConfig.from_env()).validate()
        self._transport, self._on_event = transport, on_event

    def _emit(self, event: str, trace_id: str, **fields) -> None:
        if self._on_event is not None:
            self._on_event({"event": event, "trace_id": trace_id, "model": self.config.model, "base_url": self.config.base_url, **fields})

    def _request_json(self, url: str, payload: Optional[dict], timeout_s: float) -> tuple[int, dict]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = Request(url, data=data, headers={} if payload is None else {"Content-Type": "application/json"}, method="GET" if payload is None else "POST")
        with self._transport(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return getattr(resp, "status", 200), json.loads(raw) if raw else {}

    def is_healthy(self, timeout_s: Optional[float] = None) -> bool:
        tid = uuid.uuid4().hex[:12]
        eff_timeout = self.config.health_timeout_s if timeout_s is None else float(timeout_s)
        try:
            with self._transport(Request(self.config.health_url, method="GET"), timeout=eff_timeout) as resp:
                ok = getattr(resp, "status", 200) == 200
        except Exception as exc:
            self._emit("health_check", tid, ok=False, error=str(exc))
            return False
        self._emit("health_check", tid, ok=ok)
        return ok

    def wait_until_ready(self, timeout_s: Optional[float] = None, poll_interval_s: Optional[float] = None, abort_check: Optional[Callable[[], Optional[str]]] = None) -> float:
        eff_timeout = self.config.startup_timeout_s if timeout_s is None else float(timeout_s)
        eff_poll = self.config.poll_interval_s if poll_interval_s is None else float(poll_interval_s)
        t0, deadline = time.monotonic(), time.monotonic() + eff_timeout
        while True:
            if abort_check is not None:
                if err := abort_check():
                    raise RuntimeError(err)
            if self.is_healthy(timeout_s=min(self.config.health_timeout_s, eff_poll + 1.0)):
                return time.monotonic() - t0
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Timed out waiting for Gemma server at {self.config.health_url}")
            time.sleep(eff_poll)

    def list_models(self, timeout_s: Optional[float] = None) -> list[str]:
        eff_timeout = self.config.models_timeout_s if timeout_s is None else float(timeout_s)
        try:
            _, parsed = self._request_json(self.config.models_url, None, eff_timeout)
        except (HTTPError, URLError) as e:
            raise _http_err(e, "Gemma models") from e
        data = parsed.get("data") if isinstance(parsed, dict) else None
        if not isinstance(data, list):
            raise RuntimeError("Invalid /v1/models response: missing 'data' list")
        return [str(m["id"]) for m in data if isinstance(m, dict) and m.get("id")]

    def validate_ready(self, timeout_s: Optional[float] = None) -> list[str]:
        tid = uuid.uuid4().hex[:12]
        health_t = self.config.health_timeout_s if timeout_s is None else float(timeout_s)
        models_t = self.config.models_timeout_s if timeout_s is None else float(timeout_s)
        if not self.is_healthy(timeout_s=health_t):
            self._emit("validate_ready", tid, ok=False, reason="unhealthy")
            raise RuntimeError(f"Gemma server unhealthy at {self.config.health_url}")
        models = self.list_models(timeout_s=models_t)
        if self.config.model not in models:
            self._emit("validate_ready", tid, ok=False, reason="model_missing", models=models)
            raise RuntimeError(f"Expected model {self.config.model!r} not advertised by {self.config.models_url}: {models}")
        self._emit("validate_ready", tid, ok=True, models=models)
        return models

    def chat(self, messages: list[dict], *, temperature: Optional[float] = None, max_tokens: Optional[int] = None, timeout_s: Optional[float] = None, trace_id: Optional[str] = None) -> GemmaResult:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        tid = trace_id or uuid.uuid4().hex[:12]
        payload = {"model": self.config.model, "messages": messages, "stream": False,
                   "temperature": self.config.temperature if temperature is None else float(temperature),
                   "max_tokens": self.config.max_tokens if max_tokens is None else int(max_tokens)}
        self._emit("chat_start", tid, n_messages=len(messages))
        t0 = time.perf_counter()
        try:
            _, parsed = self._request_json(self.config.chat_url, payload, self.config.timeout_s if timeout_s is None else float(timeout_s))
        except (HTTPError, URLError) as e:
            err = _http_err(e, "Gemma")
            self._emit("chat_error", tid, elapsed_s=round(time.perf_counter() - t0, 3), error=str(err))
            raise err from e
        elapsed_s = time.perf_counter() - t0
        choices = parsed.get("choices") if isinstance(parsed, dict) else None
        msg = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        text = msg.get("content", "").strip() if isinstance(msg, dict) and isinstance(msg.get("content"), str) else ""
        if not text:
            self._emit("chat_error", tid, elapsed_s=round(elapsed_s, 3), error="empty_response")
            raise RuntimeError("Invalid or empty Gemma response")
        # Different llama.cpp versions populate token counts under OpenAI usage or raw timings.
        usage, timings = parsed.get("usage") or {}, parsed.get("timings") or {}
        res = GemmaResult(text=text, trace_id=tid, elapsed_s=elapsed_s,
                          prompt_tokens=int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0),
                          completion_tokens=int(usage.get("completion_tokens") or timings.get("predicted_n") or 0),
                          prompt_per_second=float(timings.get("prompt_per_second") or 0.0), predicted_per_second=float(timings.get("predicted_per_second") or 0.0))
        # to_metrics() already includes trace_id, so avoid passing tid twice.
        self._emit("chat_ok", **res.to_metrics())
        return res

    def describe_image_bytes(self, image_bytes: bytes, prompt: str, *, mime_type: str = "image/png", **kwargs) -> GemmaResult:
        if not image_bytes:
            raise ValueError("image_bytes must be non-empty")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty")
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        return self.chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}}, {"type": "text", "text": prompt}]}], **kwargs)

    def describe_image(self, image_path: Union[str, Path], prompt: str, **kwargs) -> GemmaResult:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        data = path.read_bytes()
        return self.describe_image_bytes(data, prompt, mime_type=_infer_mime(path, data), **kwargs)


def main(argv: Optional[list[str]] = None, *, transport=urlopen) -> int:
    ap = argparse.ArgumentParser(description="Validate local Gemma llama-server readiness.")
    ap.add_argument("--validate", action="store_true", help="Check /health and /v1/models")
    ap.add_argument("--config", default=None, help="Path to gemma.yaml override")
    ap.add_argument("--base-url", default=None, help="Override server base URL")
    ap.add_argument("--host", default=None, help="Override server host/IP")
    ap.add_argument("--port", type=int, default=None, help="Override server port")
    ap.add_argument("--model", default=None, help="Override expected model alias")
    args = ap.parse_args(argv)
    eff_url = resolve_cli_base_url(args.base_url, args.host, args.port)
    cfg = GemmaConfig.from_env(config_path=args.config, base_url=eff_url)
    if args.model is not None:
        cfg = GemmaConfig(**{**cfg.__dict__, "model": args.model})
    try:
        models = GemmaClient(cfg, transport=transport).validate_ready()
        print(json.dumps({"ok": True, "base_url": cfg.base_url, "model": cfg.model, "models": models}))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "base_url": cfg.base_url, "model": cfg.model, "error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
