#!/usr/bin/env python3
"""Pure Gemma 4 multimodal voice planner and PNG/query helpers (ROS-free)."""
from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass
import json
import os
import re
import struct
import time
from typing import Callable, Optional
from urllib.request import Request, urlopen
import zlib

_STOP_WORDS = frozenset({"stop", "abort", "cancel", "freeze", "emergency", "halt"})
_NEGATED_STOP = ("do not stop", "don't stop", "never stop", "not stop")
_VALID_INTENTS = frozenset({"pick_target", "pick_all", "place", "abort", "chat"})
_LEAD_FILLER = ("pick up", "pick", "grab", "grasp", "fetch", "find", "get", "object", "the", "an", "a")
_TRAIL_FILLER = ("in front of you", "in front of me", "on the floor", "on the ground", "over there", "for me", "please")
_SYSTEM_PROMPT = (
    "You are a helpful robot assistant. Look at the camera image if provided and read the user's "
    "spoken command. Reply ONLY with strict JSON having keys \"intent\", \"target_query\", and "
    "\"spoken_reply\". \"intent\" MUST be one of: \"pick_target\", \"pick_all\", \"place\", "
    "\"abort\", \"chat\". \"target_query\" is a concise 1-3 word color+noun for the 2D detector "
    "(e.g. \"green toy\", \"yellow cup\"), or \"\" if not picking one object. "
    "\"spoken_reply\" is 1-2 concise natural English sentences to speak aloud.")


@dataclass(frozen=True)
class VoiceDecision:
  """Structured planner output mapping a spoken utterance to grasp intent and TTS text."""
  intent: str
  target_query: str
  spoken_reply: str
  used_vision: bool = False
  latency_ms: float = 0.0


class IVoicePlanner(ABC):
  """Abstract swappable voice-command planner interface."""
  @abstractmethod
  def plan(self, utterance: str, image_png_bytes: Optional[bytes] = None) -> VoiceDecision: ...


def check_immediate_stop(utterance: str) -> Optional[VoiceDecision]:
  """Return synchronous abort decision for explicit stop commands without awaiting LLM."""
  norm = re.sub(r"[^\w\s']", " ", utterance.lower())
  words = norm.split()
  if not words or any(neg in " ".join(words) for neg in _NEGATED_STOP):
    return None
  if any(w in _STOP_WORDS for w in words):
    return VoiceDecision("abort", "", "Stopping immediately.")
  return None


def clean_detector_query(raw: str) -> str:
  """Strip leading action verbs/articles and trailing location fillers for YOLO-World."""
  text = " ".join(re.sub(r"[^\w\s-]", " ", raw.lower()).split())
  changed = True
  while text and changed:
    changed = False
    for pfx in _LEAD_FILLER:
      if text == pfx:
        return ""
      if text.startswith(pfx + " "):
        text, changed = text[len(pfx) + 1:].strip(), True
        break
    for sfx in _TRAIL_FILLER:
      if text.endswith(" " + sfx):
        text, changed = text[:-(len(sfx) + 1)].strip(), True
        break
  return text


def _png_chunk(tag: bytes, body: bytes) -> bytes:
  """Build one CRC-protected PNG chunk."""
  return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)


def encode_rgb_png_bytes(
    encoding: str, width: int, height: int, step: int, data: bytes, max_width: int = 320,
) -> Optional[bytes]:
  """Downsample raw bgr8/rgb8 ROS image bytes and encode a minimal PNG using stdlib zlib."""
  enc = encoding.lower()
  if width <= 0 or height <= 0 or step < width * 3 or len(data) < height * step or enc not in ("bgr8", "rgb8"):
    return None
  stride = max(1, (width + max(1, max_width) - 1) // max(1, max_width))
  xs = range(0, width, stride)
  ys = range(0, height, stride)
  out_w, out_h = len(xs), len(ys)
  raw_rows = bytearray()
  for y in ys:
    raw_rows.append(0)
    row_base = y * step
    for x in xs:
      off = row_base + x * 3
      raw_rows.extend((data[off + 2], data[off + 1], data[off]) if enc == "bgr8" else data[off:off + 3])
  ihdr = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", out_w, out_h, 8, 2, 0, 0, 0))
  idat = _png_chunk(b"IDAT", zlib.compress(bytes(raw_rows), level=3))
  return b"\x89PNG\r\n\x1a\n" + ihdr + idat + _png_chunk(b"IEND", b"")


def fallback_parse_utterance(utterance: str) -> VoiceDecision:
  """Deterministic keyword fallback when Gemma 4 is unreachable or returns invalid JSON."""
  stop = check_immediate_stop(utterance)
  if stop is not None:
    return stop
  norm = " ".join(utterance.lower().split())
  if any(tok in norm for tok in ("put down", "drop it", "place")):
    return VoiceDecision("place", "", "Putting the object down.")
  if any(tok in norm for tok in ("pick all", "pick up all", "clean up all", "all the toys", "all objects")):
    return VoiceDecision("pick_all", "", "Okay, I will pick up the objects in order of size.")
  if any(tok in norm for tok in ("pick", "grab", "grasp", "fetch")):
    q = clean_detector_query(norm) or "object"
    return VoiceDecision("pick_target", q, f"Okay, picking up the {q}.")
  return VoiceDecision("chat", "", "The local language model is unavailable right now.")


def _extract_json_dict(raw_text: str) -> Optional[dict]:
  """Extract JSON object from plain or fenced llama.cpp completion text."""
  cleaned = raw_text.strip()
  if "```" in cleaned:
    parts = cleaned.split("```")
    cleaned = parts[1][4:].strip() if len(parts) > 1 and parts[1].startswith("json") else (parts[1].strip() if len(parts) > 1 else cleaned)
  match = re.search(r"\{.*\}", cleaned, re.DOTALL)
  if not match:
    return None
  try:
    obj = json.loads(match.group(0))
    return obj if isinstance(obj, dict) else None
  except ValueError:
    return None


class GemmaVoicePlanner(IVoicePlanner):
  """Multimodal voice planner backed by local llama.cpp OpenAI /v1/chat/completions."""

  def __init__(
      self, base_url: Optional[str] = None, model: Optional[str] = None,
      timeout_sec: float = 30.0, temperature: float = 0.1, max_tokens: int = 160,
      transport: Optional[Callable] = None,
  ) -> None:
    self._base_url = (base_url or os.environ.get("GEMMA_API_URL") or "http://127.0.0.1:8080").rstrip("/")
    self._model = model or os.environ.get("GEMMA_MODEL") or "local-gemma"
    self._timeout_sec, self._temp, self._max_tokens = float(timeout_sec), float(temperature), int(max_tokens)
    self._transport = transport or urlopen

  def plan(self, utterance: str, image_png_bytes: Optional[bytes] = None) -> VoiceDecision:
    """Resolve spoken command + optional camera snapshot into structured VoiceDecision."""
    stop = check_immediate_stop(utterance)
    if stop is not None:
      return stop
    t0 = time.monotonic()
    user_content: object = utterance
    used_vision = bool(image_png_bytes)
    if image_png_bytes:
      b64 = base64.b64encode(image_png_bytes).decode("ascii")
      user_content = [{"type": "text", "text": utterance},
                      {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]
    payload = {"model": self._model, "temperature": self._temp, "max_tokens": self._max_tokens, "stream": False,
               "messages": [{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": user_content}]}
    try:
      req = Request(self._base_url + "/v1/chat/completions", data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST")
      with self._transport(req, timeout=self._timeout_sec) as resp:
        raw_content = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
    except Exception:
      return fallback_parse_utterance(utterance)
    parsed = _extract_json_dict(str(raw_content))
    if parsed is None:
      return fallback_parse_utterance(utterance)
    intent = str(parsed.get("intent", "chat")).strip()
    if intent not in _VALID_INTENTS:
      intent = "chat"
    query = clean_detector_query(str(parsed.get("target_query", "")))
    if intent == "pick_target" and not query:
      query = clean_detector_query(utterance) or "object"
    reply = str(parsed.get("spoken_reply", "")).strip() or f"Okay, {intent.replace('_', ' ')}."
    return VoiceDecision(intent, query, reply, used_vision=used_vision, latency_ms=(time.monotonic() - t0) * 1000.0)


