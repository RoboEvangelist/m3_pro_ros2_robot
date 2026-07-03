"""Adapter: use the local Gemma server as the VisionLanguageModel.

Reuses the same llama.cpp server as the see_and_speak pipeline (no new model).
This performs a network call to the model server, so it is NOT exercised by the
offline unit tests — it's the first real adapter, to validate the port shape.

Configure with GEMMA_API_URL (defaults to loopback; on the robot, set it to the
model-server computer's LAN address).
"""
from __future__ import annotations

import json
import os
import re
from urllib.request import Request, urlopen

from grasp_overlay.core.interfaces import VisionLanguageModel
from grasp_overlay.core.models import Intent

GEMMA_URL = os.environ.get("GEMMA_API_URL", "http://127.0.0.1:8080") + "/v1/chat/completions"
GEMMA_MODEL = os.environ.get("GEMMA_MODEL", "local-gemma")

_SYSTEM = (
    "You convert a robot user command into STRICT JSON with exactly two keys: "
    '"task" and "target_label". task is one of "pick", "place", or "none". '
    "target_label is the single object to act on, lowercase, with no article. "
    'Reply with ONLY the JSON and nothing else, e.g. '
    '{"task": "pick", "target_label": "flip flop"}.'
)


class GemmaIntentParser(VisionLanguageModel):
    """Parses a natural-language command into an Intent using the Gemma server."""

    def __init__(self, url: str = GEMMA_URL, model: str = GEMMA_MODEL, timeout: float = 60.0) -> None:
        self._url = url
        self._model = model
        self._timeout = timeout

    def parse_intent(self, command: str) -> Intent:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": command},
            ],
            "temperature": 0.0,
            "max_tokens": 60,
            "stream": False,
        }
        req = Request(
            self._url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=self._timeout) as resp:
            content = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
        data = self._extract_json(content)
        return Intent(
            task=str(data.get("task", "pick")),
            target_label=str(data.get("target_label", "")).strip().lower(),
        )

    @staticmethod
    def _extract_json(text: str) -> dict:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
