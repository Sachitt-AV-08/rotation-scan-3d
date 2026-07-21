"""Rotation-Scan CLI entry point.

Standalone usage:
    rotation-scan --video input.mp4 --height 175
    python -m rotationscan --video input.mp4 --height 175
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rotation-Scan: per-degree 3D body reconstruction from a single video"
    )
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--output", default="./output/rotation_scan",
                        help="Output directory")
    parser.add_argument("--height", type=float, default=175.0,
                        help="Subject height in cm")
    parser.add_argument("--weight", type=float, default=None,
                        help="Subject weight in kg (optional, for BMI-aware volume validation)")
    parser.add_argument("--max-frames", type=int, default=1200,
                        help="Maximum frames to process")

    mask_group = parser.add_mutually_exclusive_group()
    mask_group.add_argument("--fast", action="store_true",
                            help="OpenCV MOG2 background subtraction (default)")
    mask_group.add_argument("--precise", action="store_true",
                            help="rembg at half-res on primary frames only")
    mask_group.add_argument("--full-precise", action="store_true",
                            help="rembg full-res on all frames")

    parser.add_argument("--resume", action="store_true",
                        help="Resume from checkpoint")
    parser.add_argument("--no-save-intermediates", action="store_true",
                        help="Skip saving intermediate results")
    parser.add_argument("--check-deps", action="store_true",
                        help="Check dependencies and exit")
    return parser.parse_args(argv)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
    )
    args = parse_args()

    from .pipeline_adapter import rotation_scan_available, run_rotation_scan

    deps = rotation_scan_available()
    logger.info("Dependency check:")
    for dep, available in deps.items():
        status = "[OK]" if available else "[MISSING]"
        logger.info("  %s %s", status, dep)

    if args.check_deps:
        missing = [k for k, v in deps.items() if not v]
        if missing:
            logger.error("Missing: %s", ", ".join(missing))
            logger.error("Install: pip install trimesh rembg mediapipe opencv-python numpy")
        else:
            logger.info("All dependencies available.")
        return

    if not deps.get("numpy"):
        logger.error("numpy is required. Install via: pip install numpy")
        sys.exit(1)

    if args.full_precise:
        mask_method = "rembg"
    elif args.precise:
        mask_method = "rembg_halfres"
    else:
        mask_method = "mog2"

    logger.info("Rotation-Scan: %s", args.video)
    logger.info("  height: %s cm", args.height)
    if args.weight:
        logger.info("  weight: %s kg (BMI %.1f)", args.weight, args.weight / (args.height / 100) ** 2)
    logger.info("  output: %s", args.output)
    logger.info("  masks: %s", mask_method)
    logger.info("  max-frames: %s", args.max_frames)

    result = run_rotation_scan(
        video_path=args.video,
        output_dir=args.output,
        ar_height_cm=args.height,
        weight_kg=args.weight,
        max_frames=args.max_frames,
        mask_method=mask_method,
        resume=args.resume,
        save_intermediates=not args.no_save_intermediates,
    )

    logger.info("=" * 60)
    logger.info("Rotation-Scan %s", "SUCCESS" if result["success"] else "FAILURE")
    logger.info("=" * 60)

    if not result["success"]:
        logger.error("Error: %s", result.get("error", "Unknown error"))
        sys.exit(1)

    logger.info("Mesh:   %s", result.get("rotation_scan_mesh_path", "N/A"))
    logger.info("Verts:  %d", result.get("vertex_count", 0))
    logger.info("Faces:  %d", result.get("face_count", 0))
    logger.info("Volume: %.1f L", result.get("volume_liters", 0))
    logger.info("Time:   %.1fs", result.get("duration_seconds", 0))
    logger.info("Status: %s", "PASSED" if result.get("validation_passed") else "REVIEW")

    output_dir = Path(args.output) / "rotation_scan"
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "rotation_scan_result.json"

    clean_result = {}
    for k, v in result.items():
        if isinstance(v, (str, int, float, bool)):
            clean_result[k] = v
        elif k == "validation_report":
            clean_result[k] = v
        elif k == "ellipse_params":
            clean_result[k] = {seg: {kk: vv for kk, vv in p.items()
                                      if kk != "fallback"}
                               for seg, p in v.items()}

    with open(str(result_path), "w") as f:
        json.dump(clean_result, f, indent=2, default=str)
    logger.info("Result saved to %s", result_path)


if __name__ == "__main__":
    main()
