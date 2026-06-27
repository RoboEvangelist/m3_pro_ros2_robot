#!/usr/bin/env python3
"""
Quick test: send image to Gemma 4, get visual description.
No external deps needed (uses urllib from stdlib).

Usage:
  python3 ~/gemma4_overlay/test_gemma4_vision.py [image_path]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gemma4_interface import chat_with_gemma

image_path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/M3Pro_ws/src/largemodel/largemodel/seewhat.png"
)

if not os.path.isfile(image_path):
    print(f"❌ Image not found: {image_path}")
    print("   Trigger 'seewhat' first or provide an image path.")
    sys.exit(1)

print(f"📷 Image: {image_path}")
print(f"🔗 API:   {os.environ.get('GEMMA_API_URL', 'http://127.0.0.1:18080')}")
print("⏳ Waiting for Gemma 4...\n")

resp = chat_with_gemma(
    "Describe what you see in this image in detail.",
    image_path=image_path,
    history=[{"role": "system", "content": "You are a robot vision assistant."}],
)
print("🤖 Gemma 4:\n" + resp)
