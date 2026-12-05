"""Shared YAML configuration loader and validator for gemma4_overlay.

Precedence across all overlay tools: CLI flags > environment overrides > YAML.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import yaml

CONFIG_DIR = Path(__file__).resolve().parent / "config"
DEFAULT_GEMMA_YAML = CONFIG_DIR / "gemma.yaml"
DEFAULT_PIPELINE_YAML = CONFIG_DIR / "see_and_speak.yaml"

# Fallback launch-time network targets when neither CLI flags nor GEMMA_* env are set.
DEFAULT_SERVER_BIND_HOST = "0.0.0.0"
DEFAULT_SERVER_PORT = 8080
DEFAULT_CLIENT_BASE_URL = "http://127.0.0.1:8080"

_SERVER_ENV_MAP = (
    ("GEMMA_SERVER_BIN", "binary"),
    ("GEMMA_HF_MODEL", "hf_model"),
    ("GEMMA_ALIAS", "alias"),
    ("GEMMA_CTX", "context_length"),
    ("GEMMA_NGL", "n_gpu_layers"),
    ("GEMMA_REASONING", "reasoning"),
)


def _require_dict(obj: Any, label: str) -> dict:
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"Expected non-empty mapping for {label}")
    return dict(obj)


def _require_str(val: Any, label: str) -> str:
    if not isinstance(val, str) or not val.strip() or "\n" in val or "\r" in val:
        raise ValueError(f"{label} must be a non-empty single-line string, got {val!r}")
    return val.strip()


def _parse_int(val: Any, label: str, *, min_value: Optional[int] = None, max_value: Optional[int] = None) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{label} must be an integer, got {val!r}")
    try:
        parsed = int(str(val).strip()) if isinstance(val, str) else int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer, got {val!r}") from exc
    if min_value is not None and parsed < min_value:
        raise ValueError(f"{label} must be >= {min_value}, got {parsed}")
    if max_value is not None and parsed > max_value:
        raise ValueError(f"{label} must be <= {max_value}, got {parsed}")
    return parsed


def load_yaml_mapping(path: Union[str, Path]) -> dict:
    """Load a YAML file and verify its root document is a non-empty mapping."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return _require_dict(data, str(cfg_path))


def load_gemma_yaml(
    config_path: Optional[Union[str, Path]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> dict:
    """Load and structurally validate server + client sections from gemma.yaml."""
    env = os.environ if environ is None else environ
    path = config_path or env.get("GEMMA_CONFIG") or DEFAULT_GEMMA_YAML
    data = load_yaml_mapping(path)
    server = _require_dict(data.get("server"), "gemma.yaml:server")
    client = _require_dict(data.get("client"), "gemma.yaml:client")
    _require_dict(client.get("endpoints"), "gemma.yaml:client.endpoints")
    return {"server": server, "client": client}


def resolve_server_settings(
    config_path: Optional[Union[str, Path]] = None,
    environ: Optional[Mapping[str, str]] = None,
    *,
    bind_host: Optional[str] = None,
    port: Optional[Union[int, str]] = None,
) -> dict:
    """Resolve server settings from gemma.yaml + GEMMA_* env + CLI host/port."""
    env = os.environ if environ is None else environ
    raw = dict(load_gemma_yaml(config_path=config_path, environ=env)["server"])
    for env_key, cfg_key in _SERVER_ENV_MAP:
        if env_key in env:
            raw[cfg_key] = env[env_key]

    allowed = [str(x) for x in raw.get("allowed_reasoning", ())]
    if not allowed:
        raise ValueError("server.allowed_reasoning must be a non-empty list")
    reasoning = _require_str(raw.get("reasoning"), "GEMMA_REASONING / server.reasoning")
    if reasoning not in allowed:
        raise ValueError(f"GEMMA_REASONING must be one of {allowed}, got {reasoning!r}")

    eff_host = bind_host if bind_host is not None else (env["GEMMA_BIND_HOST"] if "GEMMA_BIND_HOST" in env else DEFAULT_SERVER_BIND_HOST)
    eff_port = port if port is not None else (env["GEMMA_PORT"] if "GEMMA_PORT" in env else DEFAULT_SERVER_PORT)

    return {
        "binary": _require_str(raw.get("binary"), "GEMMA_SERVER_BIN / server.binary"),
        "hf_model": _require_str(raw.get("hf_model"), "GEMMA_HF_MODEL / server.hf_model"),
        "alias": _require_str(raw.get("alias"), "GEMMA_ALIAS / server.alias"),
        "bind_host": _require_str(eff_host, "--host / GEMMA_BIND_HOST"),
        "port": _parse_int(eff_port, "--port / GEMMA_PORT", min_value=1, max_value=65535),
        "context_length": _parse_int(raw.get("context_length"), "GEMMA_CTX / server.context_length", min_value=1),
        "n_gpu_layers": _parse_int(raw.get("n_gpu_layers"), "GEMMA_NGL / server.n_gpu_layers"),
        "reasoning": reasoning,
    }


def load_pipeline_yaml(
    config_path: Optional[Union[str, Path]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> dict:
    """Load and validate invariant camera, paths, audio, and language settings."""
    env = os.environ if environ is None else environ
    path = config_path or env.get("SEE_AND_SPEAK_CONFIG") or DEFAULT_PIPELINE_YAML
    data = load_yaml_mapping(path)
    camera = _require_dict(data.get("camera"), "see_and_speak.yaml:camera")
    _require_dict(data.get("paths"), "see_and_speak.yaml:paths")
    audio = _require_dict(data.get("audio"), "see_and_speak.yaml:audio")
    langs = _require_dict(data.get("languages"), "see_and_speak.yaml:languages")

    _parse_int(camera.get("width"), "camera.width", min_value=1)
    _parse_int(camera.get("height"), "camera.height", min_value=1)
    _parse_int(audio.get("channels"), "audio.channels", min_value=1)
    _parse_int(audio.get("sample_width_bytes"), "audio.sample_width_bytes", min_value=1)
    if not isinstance(audio.get("players"), list) or not audio["players"]:
        raise ValueError("audio.players must be a non-empty list")
    for name, entry in langs.items():
        cfg = _require_dict(entry, f"languages.{name}")
        _require_str(cfg.get("voice"), f"languages.{name}.voice")
        _require_str(cfg.get("prompt"), f"languages.{name}.prompt")
    return data


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Validate and print YAML config values.")
    ap.add_argument("--config", default=None, help="Path to gemma.yaml override")
    ap.add_argument("--host", default=None, help="Override bind host/IP at launch")
    ap.add_argument("--port", default=None, help="Override bind port at launch")
    ap.add_argument("--print-server-lines", action="store_true", help="Emit 8 server fields one per line")
    args = ap.parse_args(argv)
    try:
        if args.print_server_lines:
            cfg = resolve_server_settings(config_path=args.config, bind_host=args.host, port=args.port)
            if shutil.which(cfg["binary"]) is None:
                raise ValueError(f"server binary not found: {cfg['binary']}")
            # Keep order synced with start-gemma.sh mapfile indices 0..7.
            for key in ("binary", "hf_model", "alias", "bind_host", "port", "context_length", "n_gpu_layers", "reasoning"):
                print(cfg[key])
            return 0
        load_gemma_yaml(config_path=args.config)
        load_pipeline_yaml()
        return 0
    except (ValueError, FileNotFoundError, yaml.YAMLError) as exc:
        print(f"[start-gemma] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
