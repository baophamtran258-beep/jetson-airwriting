# Jetson Nano FaceID and Air-Writing

Target: Jetson Nano 4 GB, JetPack 4.6.1 (L4T R32.7.1), Python 3.6.

**Safety status:** SPI transmission and gesture control are disabled. MediaPipe Hands does not establish hand ownership. Face authentication is experimental and does not prove that no other person is present. Do not use this software to drive motors.

This snapshot was checked for Python 3.6 syntax and with local unit tests on another machine. It has not been validated on Jetson, camera, CUDA, RAM, FPS, or STM32. Dependency pins in requirements_jetson.txt are historical deployment targets, not a verified installation recipe; Jetson-specific wheels and InsightFace buffalo_s must be separately obtained and validated. Do not blindly run pip install on Jetson without verifying compatible wheels.

## Local setup

Use a compatible Python 3.6 environment with MediaPipe, OpenCV, NumPy, PyTorch, ONNX Runtime, InsightFace, Pillow, and easydict. Import mediapipe before other native AI libraries. Place one consenting, clearly identifiable face per JPG/PNG image in `team_faces/`; face images are deliberately not included in Git. `FaceAnalysis` requires buffalo_s model files separately.

Run from the repository root:

```sh
python main_ai_pipeline.py --source 0
```

Use `--source` with a USB camera number or RTSP URL. `r` locks the session; `q` exits. A graphical display is required. Do not put credentials in source code or version control.

For Jetson Nano power, use the proper 5.1 V barrel supply and J48 configuration per NVIDIA's board documentation; do not use Orin power instructions.

## Contents

The main pipeline, required model modules and existing weights are included. Test files, training data, face photos, STM32 firmware, and the older deploy-package copy are excluded. Model weights and third-party components may carry their own usage restrictions; verify their provenance before redistribution. Original project license is in LICENSE.

