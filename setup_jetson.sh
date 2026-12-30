#!/usr/bin/env bash
# Read-only preflight. Installation is documented in the Ubuntu guide.
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
status=0
echo 'Jetson Nano preflight (no installation, sudo, SPI transfers or configuration changes)'
echo "Project: $SCRIPT_DIR"
echo "Architecture: $(uname -m)"
if [ "$(uname -m)" != aarch64 ]; then echo 'FAIL: expected aarch64'; status=1; fi
if [ -r /etc/nv_tegra_release ]; then cat /etc/nv_tegra_release; else echo 'WARN: L4T release not found'; status=1; fi
df -h /
free -h
if ! command -v python >/dev/null 2>&1; then
    echo 'FAIL: activate your airobot environment before running this script'
    exit 1
fi
python -c 'import sys; print("Python:", sys.version); sys.exit(0 if sys.version_info[:2] == (3, 6) else 1)' || status=1
for item in main_ai_pipeline.py src/session_safety.py resources/command_cnn_mnop.pth resources/detection_model/deploy.prototxt resources/detection_model/Widerface-RetinaFace.caffemodel resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth resources/anti_spoof_models/4_0_0_80x80_MiniFASNetV1SE.pth; do
    if [ ! -f "$SCRIPT_DIR/$item" ]; then echo "FAIL: missing $item"; status=1; fi
done
if [ ! -d "$SCRIPT_DIR/team_faces" ]; then echo 'FAIL: missing team_faces directory'; status=1; fi
echo 'This preflight does not prove imports, CUDA, camera, model inference, or motor safety.'
echo 'Follow HUONG_DAN_UBUNTU_ARCHICONDA_JETSON.md for installation and validation.'
exit "$status"
