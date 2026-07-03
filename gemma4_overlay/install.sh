#!/bin/bash
# ============================================================================
# Gemma 4 Multimodal Overlay - Install
# ============================================================================
# Deploys overlay WITHOUT modifying any original Yahboom files.
# Creates only NEW files in ~/gemma4_overlay/ and one .pth in install/.
#
# TO REVERT:
#   python3 ~/gemma4_overlay/activate.py off
# ============================================================================
set -e

OVERLAY_DIR="$HOME/gemma4_overlay"
SITE_PACKAGES="$HOME/M3Pro_ws/install/largemodel/lib/python3.10/site-packages"

if [ ! -f "$OVERLAY_DIR/gemma4_interface.py" ]; then
    echo "ERROR: gemma4_interface.py not found in $OVERLAY_DIR"
    exit 1
fi

chmod +x "$OVERLAY_DIR/launch_gemma4.py" 2>/dev/null || true
chmod +x "$OVERLAY_DIR/test_gemma4_vision.py" 2>/dev/null || true

python3 "$OVERLAY_DIR/activate.py"

echo ""
echo "Done. Launch with:  python3 ~/gemma4_overlay/launch_gemma4.py"
echo "Test with:          python3 ~/gemma4_overlay/test_gemma4_vision.py"
