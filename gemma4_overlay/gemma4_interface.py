"""
Gemma 4 Multimodal Interface for Yahboom ROSMASTER M3 PRO
----------------------------------------------------------
Faithfully reproduces the REAL Yahboom inference method body, but adds the
missing image-content block so Gemma 4 actually receives the camera frame.

Confirmed structure of the target method (from the running install copy):
    if self.use_local_gemma:
        user_msg = input
        if map_mapping: user_msg += "\\n\\n地图映射:\\n" + map_mapping
        self.Multimodalmessages.append({"role": "user", "content": user_msg})
        answer = self.local_gemma.chat_with_history(self.Multimodalmessages, temperature=0.0)
        self.Multimodalmessages.append({"role": "assistant", "content": answer})
        return [True, answer, None]

The ONLY change: when image_path is provided, build a multi-element
content list with an image_url block (base64) + the text.

We REUSE the instance's own helpers (self.encode_image, self.local_gemma)
so transport/model-client behavior stays identical to the original.

No external deps. Original Yahboom files are NEVER modified.
"""
import base64
import os

DEFAULT_IMAGE_PATH = os.environ.get(
    "SEEWHAT_IMAGE_PATH",
    os.path.expanduser("~/M3Pro_ws/src/largemodel/largemodel/seewhat.png"),
)


def _detect_mime(image_path: str) -> str:
    ext = os.path.splitext(image_path)[1].lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(ext, "image/png")


def _encode(self, image_path: str) -> str:
    """Use the instance's encode_image if present, else encode here."""
    if hasattr(self, "encode_image"):
        try:
            return self.encode_image(image_path)
        except Exception:
            pass
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_replacement(orig_method):
    """
    Return a replacement method that mirrors the real Yahboom method but
    injects the image when image_path is provided. Falls back to the
    original method for any path we don't handle (e.g. non-local-gemma).
    """
    def replacement(self, input, map_mapping=None, image_path=None, *args, **kwargs):
        # Only override the local-gemma branch; defer everything else.
        if not getattr(self, "use_local_gemma", False):
            if orig_method is not None:
                return orig_method(self, input, map_mapping, image_path, *args, **kwargs)
            return [False, "use_local_gemma is False; no original method", None]

        try:
            user_msg = input
            if map_mapping:
                user_msg += "\n\n地图映射:\n" + map_mapping

            # Resolve image path: explicit arg -> instance attr -> default file
            img = image_path or getattr(self, "image_save_path", None)
            if not (img and os.path.isfile(str(img))):
                img = DEFAULT_IMAGE_PATH if os.path.isfile(DEFAULT_IMAGE_PATH) else None

            if img is not None:
                image_data = _encode(self, img)
                mime = _detect_mime(img)
                content = [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{image_data}"},
                    },
                    {"type": "text", "text": user_msg},
                ]
                print(f"[gemma4] sending image to Gemma 4: {img}")
            else:
                content = user_msg
                print("[gemma4] no image available; text-only request")

            self.Multimodalmessages.append({"role": "user", "content": content})
            answer = self.local_gemma.chat_with_history(
                self.Multimodalmessages, temperature=0.0
            )
            self.Multimodalmessages.append({"role": "assistant", "content": answer})
            return [True, answer, None]
        except Exception as e:
            return [False, "LocalGemma execution error: %s" % e, None]

    return replacement


# ===========================================================================
# Standalone helpers — used ONLY by test_gemma4_vision.py (outside ROS, where
# self.local_gemma is not available). Uses urllib from stdlib.
# ===========================================================================
def chat_with_gemma(prompt, image_path=None, history=None):
    import json
    from urllib.request import Request, urlopen
    from urllib.error import URLError, HTTPError

    api = os.environ.get("GEMMA_API_URL", "http://127.0.0.1:18080")
    model = os.environ.get("GEMMA_MODEL", "local-gemma")

    messages = list(history) if history else []
    content = []
    if image_path and os.path.isfile(image_path):
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{_detect_mime(image_path)};base64,{b64}"},
        })
    content.append({"type": "text", "text": prompt})
    messages.append({"role": "user", "content": content})

    payload = json.dumps({
        "model": model, "messages": messages,
        "max_tokens": 1024, "temperature": 0.0,
    }).encode("utf-8")
    req = Request(f"{api}/v1/chat/completions", data=payload,
                  headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
    except (URLError, HTTPError, Exception) as e:
        return f"[Gemma4 Error] {e}"
