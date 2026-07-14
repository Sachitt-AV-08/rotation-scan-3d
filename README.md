# Rotation-Scan 3D

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![DOI](https://img.shields.io/badge/doi-10.5281/zenodo.xxxxxxx-blue)](https://doi.org/10.5281/zenodo.xxxxxxx)

**No-GPU 3D scanning from a phone rotation video.** Works on any laptop with a CPU. No depth AI, no neural network, no CUDA required.

Given a video of a person slowly rotating in front of a static camera, Rotation-Scan reconstructs a watertight 3D body mesh by measuring silhouette widths at 360 angles and fitting ellipses to each body segment.

## How it works

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Frame Pipeline │ ──→ │  Angle Detection │ ──→ │ Ellipse Fitting │ ──→ │  Mesh Assembly  │
│  (masks +       │     │  (FFT sine fit   │     │  (RANSAC / grid  │     │  (SDF fusion +  │
│   landmarks)    │     │   + Kalman)      │     │   search)        │     │   marching cubes)│
└─────────────────┘     └──────────────────┘     └─────────────────┘     └─────────────────┘
```

1. **Frame extraction** — pull frames from video, extract binary masks (MOG2 background sub or rembg), detect MediaPipe pose landmarks
2. **Angle detection** — FFT-based sine fitting on hip/shoulder Z-coordinates, assigns each frame a rotation angle (0-359°). Kalman filter smooths the trajectory
3. **Ellipse fitting** — for each of 12 body segments, measures apparent width at every angle and fits an ellipse via RANSAC + grid search (w²/4 = a² + (b²-a²)cos²(θ-θ₀))
4. **Mesh assembly** — stacks fitted ring cross-sections, merges via parametric SDF and marching cubes into a single watertight body mesh

## Quickstart

```bash
pip install rotation-scan-3d

rotation-scan --video demo.mp4 --height 175

# With weight for volume calibration:
rotation-scan --video demo.mp4 --height 175 --weight 72

# Precise masks (requires rembg):
rotation-scan --video demo.mp4 --height 175 --precise

# Only check dependencies:
rotation-scan --check-deps
```

## Requirements

| Package | Minimum | Notes |
|---------|---------|-------|
| Python | 3.9 | — |
| opencv-python | 4.5 | Core: frame I/O, MOG2 masks |
| numpy | 1.21 | All numerical work |
| scipy | 1.7 | Gaussian smoothing |
| trimesh | 3.12 | Mesh I/O, marching cubes |
| *rembg* | 0.8 | *Optional:* neural background removal |
| *mediapipe* | 0.10 | *Optional:* pose/face landmarks |
| *scikit-image* | 0.19 | *Optional:* marching cubes |

## Comparison with neural depth methods

| Method | GPU | Output | Speed | Quality | Cost |
|--------|-----|--------|-------|---------|------|
| **Rotation-Scan** | **No** | **Watertight mesh** | **~3 min** (300 frames) | **Good proportions** | **Free** |
| Depth Anything V2 | Yes (8GB+) | Per-frame depth map | ~2 min | Better local detail | Needs GPU |
| PIFuHD | Yes (16GB+) | Implicit surface | ~30 min | Photorealistic | Needs GPU |
| ECON | Yes (8GB+) | Explicit mesh | ~5 min | Best detail | Complex setup |

Rotation-Scan is the only option that runs on any laptop. It captures body proportions accurately (shoulder/hip ratio, limb taper, volume) but lacks fine surface detail like facial features or muscle definition.

## Output

| File | Description |
|------|-------------|
| `output/rotation_scan/rotation_scan_mesh.obj` | Final watertight body mesh |
| `output/rotation_scan/validation_report.json` | VEDA validation metrics |
| `output/rotation_scan/ellipse_params.json` | Per-segment ellipse fits |
| `output/rotation_scan/rotation_scan_result.json` | Summary result |

## Testing

```bash
pip install -e ".[all]"
python -m pytest tests/
```

## License

MIT
