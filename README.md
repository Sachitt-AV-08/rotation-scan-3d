# Rotation-Scan 3D

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![COSMIC Ecosystem](https://img.shields.io/badge/COSMIC-Ecosystem-purple.svg)](https://github.com/cosmic)

**No-GPU 3D body scanning from a phone rotation video. CPU-only, zero neural networks.**

Rotation-Scan reconstructs a watertight 3D body mesh by measuring silhouette widths at 360 angles and fitting ellipses to 12 body segments. It runs on any laptop — no CUDA, no depth AI, no GPU required.

## Features

- **CPU-only** — works on any machine with Python and OpenCV
- **No neural networks** — purely geometric: FFT angle detection + ellipse fitting
- **12 body segments** — head, chest, waist, hips, upper/lower arms, hands, upper/lower legs, feet
- **Watertight output** — SDF fusion + marching cubes produces print-ready meshes
- **Volume calibration** — weight-based scaling preserves accurate body proportions
- **VEDA validation** — automated height, volume, symmetry, and proportion checks
- **Precise masks** — optional rembg neural background removal for cleaner silhouettes
- **Kalman smoothing** — trajectory filtering for robust angle assignment

## Quick Start

```bash
pip install rotation-scan-3d
rotation-scan --video demo.mp4 --height 175
```

## Install

```bash
git clone https://github.com/cosmic/rotation-scan-3d.git
cd rotation-scan-3d
pip install -e .
```

### Requirements

| Package | Minimum | Purpose |
|---------|---------|---------|
| Python | 3.10 | Runtime |
| opencv-python | 4.5 | Frame I/O, MOG2 background masks |
| numpy | 1.21 | Numerical computation |
| scipy | 1.7 | Gaussian smoothing, optimization |
| trimesh | 3.12 | Mesh I/O, marching cubes |
| *rembg* | 0.8 | *Optional:* neural background removal |
| *mediapipe* | 0.10 | *Optional:* pose and face landmarks |
| *scikit-image* | 0.19 | *Optional:* marching cubes backend |

## Usage

```bash
# Basic scan
rotation-scan --video demo.mp4 --height 175

# With weight for volume calibration
rotation-scan --video demo.mp4 --height 175 --weight 72

# Precise masks (requires rembg)
rotation-scan --video demo.mp4 --height 175 --precise

# Check dependencies only
rotation-scan --check-deps
```

| Flag | Default | Description |
|------|---------|-------------|
| `--video` | required | Input rotation video |
| `--height` | 175 | Subject height in cm |
| `--weight` | — | Subject weight in kg (volume calibration) |
| `--precise` | off | Use rembg neural masks |
| `--output-dir` | output | Output directory |

## Architecture

```
Frame Pipeline → Angle Detection → Segment Tracking → Ellipse Fitting → Mesh Assembly
  (masks +         (FFT sine fit      (per-segment       (RANSAC +         (parametric SDF
   landmarks)       + Kalman)          width at 360°)     grid search)       + marching cubes)
```

1. **Frame extraction** — pull frames, extract binary masks (MOG2 or rembg), detect MediaPipe landmarks
2. **Angle detection** — FFT-based sine fitting on hip/shoulder Z-coordinates, Kalman smoothing
3. **Ellipse fitting** — measure apparent width per segment per angle, fit ellipse parameters
4. **Mesh assembly** — stack ring cross-sections, fuse via SDF, extract surface with marching cubes

### Comparison with Neural Methods

| Method | GPU | Output | Speed | Cost |
|--------|-----|--------|-------|------|
| **Rotation-Scan** | **No** | **Watertight mesh** | **~3 min** | **Free** |
| Depth Anything V2 | 8GB+ | Depth map | ~2 min | GPU required |
| PIFuHD | 16GB+ | Implicit surface | ~30 min | GPU required |
| ECON | 8GB+ | Explicit mesh | ~5 min | GPU required |

## Output

| File | Description |
|------|-------------|
| `rotation_scan_mesh.obj` | Final watertight body mesh |
| `validation_report.json` | VEDA validation metrics |
| `ellipse_params.json` | Per-segment ellipse fits |
| `rotation_scan_result.json` | Summary result |

## Testing

```bash
pip install -e ".[all]"
python -m pytest tests/
```

## License

MIT
