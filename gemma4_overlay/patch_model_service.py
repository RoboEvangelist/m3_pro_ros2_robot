"""
Monkey-patch for Yahboom's installed model_service.

Imports BEFORE model_service runs and replaces TaskExecution with our
multimodal version. Original source files are never touched.
"""
import sys, os

overlay_dir = os.path.dirname(os.path.abspath(__file__))
if overlay_dir not in sys.path:
    sys.path.insert(0, overlay_dir)

from gemma4_interface import TaskExecution


def apply_patch():
    try:
        import utils.large_model_interface as original
        original._orig_TaskExecution = getattr(original, "TaskExecution", None)
        original.TaskExecution = TaskExecution
        print("[gemma4] ✅ Patched TaskExecution with Gemma 4 multimodal")
        return True
    except ImportError as e:
        print(f"[gemma4] ⚠️  Could not patch: {e}")
        return False


apply_patch()
