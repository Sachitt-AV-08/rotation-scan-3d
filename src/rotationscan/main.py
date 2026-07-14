"""Rotation-Scan CLI entry point.

Standalone usage:
    rotation-scan --video input.mp4 --height 175
    rotation-scan --video input.mp4 --height 175 --precise
    rotation-scan --video input.mp4 --height 175 --fast
"""

import argparse
import json
import sys
from pathlib import Path


def parse_args(argv=None):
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


def main():
    args = parse_args()

    from .pipeline_adapter import rotation_scan_available, run_rotation_scan

    deps = rotation_scan_available()
    print("Rotation-Scan dependency check:")
    for dep, available in deps.items():
        status = "[OK]" if available else "[MISSING]"
        print(f"  {status} {dep}")

    if args.check_deps:
        missing = [k for k, v in deps.items() if not v]
        if missing:
            print(f"\nMissing: {', '.join(missing)}")
            print("Install: pip install trimesh rembg mediapipe opencv-python numpy")
        else:
            print("\nAll dependencies available.")
        return

    if not deps.get("numpy"):
        print("ERROR: numpy is required. Install via: pip install numpy")
        sys.exit(1)

    if args.full_precise:
        mask_method = "rembg"
    elif args.precise:
        mask_method = "rembg_halfres"
    else:
        mask_method = "mog2"

    print(f"\nRotation-Scan: {args.video}")
    print(f"  height: {args.height} cm")
    if args.weight:
        print(f"  weight: {args.weight} kg (BMI {args.weight/(args.height/100)**2:.1f})")
    print(f"  output: {args.output}")
    print(f"  masks: {mask_method}")
    print(f"  max-frames: {args.max_frames}")
    print()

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

    print(f"\n{'='*60}")
    print(f"Rotation-Scan {'SUCCESS' if result['success'] else 'FAILURE'}")
    print(f"{'='*60}")

    if not result["success"]:
        print(f"Error: {result.get('error', 'Unknown error')}")
        sys.exit(1)

    print(f"Mesh:   {result.get('rotation_scan_mesh_path', 'N/A')}")
    print(f"Verts:  {result.get('vertex_count', 0)}")
    print(f"Faces:  {result.get('face_count', 0)}")
    print(f"Volume: {result.get('volume_liters', 0):.1f} L")
    print(f"Time:   {result.get('duration_seconds', 0):.1f}s")
    print(f"Status: {'PASSED' if result.get('validation_passed') else 'REVIEW'}")
    print()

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
    print(f"Result saved to {result_path}")


if __name__ == "__main__":
    main()
