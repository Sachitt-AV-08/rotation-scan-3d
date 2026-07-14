#!/usr/bin/env python
"""Demo: create a synthetic rotating silhouette and run rotation-scan on it.

Generates a synthetic video of an ellipse rotating on a dark background,
then runs the rotation-scan pipeline to reconstruct it. Tests the full
pipeline without needing a real video or GPU.

Usage:
    python examples/demo_synthetic.py
"""

import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


def make_synthetic_rotation_video(output_path, duration_sec=6, fps=30, 
                                   body_width=100, body_height=300,
                                   bg_color=(0, 0, 0), fg_color=(200, 200, 200)):
    """Generate a synthetic video of an ellipse rotating on dark background.
    
    The ellipse rotates a full 360 degrees over the video duration. This
    mimics a person rotating in front of a static camera.
    """
    h, w = 480, 640
    cx, cy = w // 2, h // 2
    total_frames = duration_sec * fps
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    for i in range(total_frames):
        frame = np.full((h, w, 3), bg_color, dtype=np.uint8)
        angle_deg = (i / total_frames) * 360.0
        angle_rad = np.radians(angle_deg)

        # Rotating ellipse: width modulates with cos(angle), height is fixed
        rw = int(body_width * (0.5 + 0.5 * abs(np.cos(angle_rad))))
        rh = body_height
        axes = (max(rw // 2, 2), max(rh // 2, 2))
        cv2.ellipse(frame, (cx, cy), axes, 0, 0, 360, fg_color, -1)
        out.write(frame)

    out.release()
    print(f"Generated {total_frames} frames at {fps} fps")
    print(f"Video: {output_path}")
    return str(output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Rotation-Scan demo: synthetic rotating ellipse"
    )
    parser.add_argument("--height", type=float, default=175.0,
                        help="Simulated height in cm")
    parser.add_argument("--output", default=None,
                        help="Output directory for rotation scan results")
    args = parser.parse_args()

    # Generate synthetic video
    tmp_dir = Path(tempfile.mkdtemp(prefix="rotation_scan_demo_"))
    video_path = tmp_dir / "synthetic_rotation.mp4"

    print("=" * 60)
    print("Rotation-Scan Demo: Synthetic Rotating Ellipse")
    print("=" * 60)
    print()
    print(f"Generating synthetic video...")
    print(f"  This creates a rotating ellipse on a dark background,")
    print(f"  which mimics a person turning in front of the camera.")
    print()

    make_synthetic_rotation_video(video_path)

    output_dir = args.output or str(tmp_dir / "output")
    print()
    print(f"Running rotation-scan pipeline...")
    print(f"  Using MOG2 background subtraction (default, fast)")
    print(f"  No mediapipe landmarks available — using fallback angle estimation")
    print()

    # Import and run
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from rotationscan.pipeline_adapter import run_rotation_scan

    result = run_rotation_scan(
        video_path=str(video_path),
        output_dir=output_dir,
        ar_height_cm=args.height,
        max_frames=600,
        mask_method="mog2",
        save_intermediates=True,
    )

    print()
    if result.get("success"):
        print("Demo completed successfully!")
        print(f"  Mesh: {result.get('rotation_scan_mesh_path', 'N/A')}")
        print(f"  Vertices: {result.get('vertex_count', 0)}")
        print(f"  Faces: {result.get('face_count', 0)}")
        print(f"  Volume: {result.get('volume_liters', 0):.1f} L")
    else:
        print(f"Demo failed: {result.get('error', 'Unknown error')}")
        sys.exit(1)


if __name__ == "__main__":
    main()
