"""Pipeline adapter: run full rotation-scan pipeline with checkpointing."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from .frame_pipeline import run_frame_pipeline
from .angle_detector import run_angle_detection
from .segment_tracker import run_segment_tracking
from .ellipse_fitter import run_ellipse_fitting, estimate_body_volume
from .body_assembler import run_body_assembly
from .veda_validator import run_validation

logger = logging.getLogger(__name__)

try:
    import trimesh
    _HAS_TRIMESH = True
except ImportError:
    _HAS_TRIMESH = False


def rotation_scan_available() -> dict[str, bool]:
    """Check which Rotation-Scan dependencies are installed."""
    deps: dict[str, bool] = {
        "numpy": True,
        "cv2": True,
        "trimesh": _HAS_TRIMESH,
    }
    try:
        import rembg
        deps["rembg"] = True
    except ImportError:
        deps["rembg"] = False

    try:
        import mediapipe
        deps["mediapipe"] = True
    except ImportError:
        deps["mediapipe"] = False

    return deps


def run_rotation_scan(
    video_path: str | Path,
    output_dir: str | Path,
    ar_height_cm: float = 175.0,
    weight_kg: float | None = None,
    max_frames: int = 1200,
    mask_method: str = "mog2",
    resume: bool = False,
    save_intermediates: bool = True,
) -> dict[str, Any]:
    start_time = time.time()
    output_dir = Path(output_dir)
    rotation_dir = output_dir / "rotation_scan"
    rotation_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = rotation_dir / "checkpoint.json"

    def _load_checkpoint():
        if not resume or not checkpoint_path.exists():
            return {}
        try:
            with open(str(checkpoint_path)) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}

    def _save_checkpoint(stage, data):
        cp = _load_checkpoint()
        cp[stage] = {"status": True, "data": data}
        with open(str(checkpoint_path), "w") as f:
            json.dump(cp, f, indent=2, default=str)

    def _stage_completed(stage):
        cp = _load_checkpoint()
        return cp.get(stage, {}).get("status", False)

    result = {
        "success": False,
        "stage": "rotation_scan",
    }

    # Stage 1: Frame pipeline
    if resume and _stage_completed("frame_pipeline"):
        logger.info("Skipping frame_pipeline (checkpoint)")
        filtered_frames = None
        logger.info("  (frames not stored in checkpoint — must re-run)")
    else:
        logger.info("Stage 1/6: Frame pipeline")
        filtered_frames = run_frame_pipeline(video_path, max_frames=max_frames, mask_method=mask_method)
        if len(filtered_frames) < 10:
            return {
                **result,
                "error": f"Too few valid frames: {len(filtered_frames)}",
                "duration_seconds": time.time() - start_time,
            }
        _save_checkpoint("frame_pipeline", {"frame_count": len(filtered_frames)})

    # Stage 2: Angle detection
    if resume and _stage_completed("angle_detection"):
        logger.info("Skipping angle_detection (checkpoint)")
        primary_frames = None
        supplementary_frames = None
    else:
        logger.info("Stage 2/6: Angle detection")
        primary_frames, supplementary_frames, coverage, angle_stats = \
            run_angle_detection(filtered_frames)

        covered = sum(1 for c in coverage.values() if c > 0)
        if covered < 180:
            logger.warning("Only %d/360 degrees covered (< 180)", covered)
        _save_checkpoint("angle_detection", {
            "coverage": covered,
            "angle_stats": angle_stats,
        })

    # Stage 3: Segment tracking
    if resume and _stage_completed("segment_tracking"):
        logger.info("Skipping segment_tracking (checkpoint)")
        cp = _load_checkpoint()
        seg_data = cp["segment_tracking"]["data"]
        widths_cm = seg_data.get("widths_cm")
        widths_filled = seg_data.get("widths_filled")
        lengths_cm = seg_data.get("lengths_cm")
        calibration = seg_data.get("calibration")
    else:
        logger.info("Stage 3/6: Segment tracking")
        widths_cm, widths_filled, lengths_cm, calibration = \
            run_segment_tracking(primary_frames, supplementary_frames, ar_height_cm)

        if save_intermediates:
            np.savez(str(rotation_dir / "widths_cm.npz"), **{
                k: np.array(v) for k, v in widths_cm.items()
            })
            np.savez(str(rotation_dir / "widths_filled.npz"), **{
                k: np.array(v) for k, v in widths_filled.items()
            })
            with open(str(rotation_dir / "lengths_cm.json"), "w") as f:
                json.dump(lengths_cm, f, indent=2)
            with open(str(rotation_dir / "calibration.json"), "w") as f:
                json.dump(calibration, f, indent=2, default=str)

        _save_checkpoint("segment_tracking", {
            "lengths_cm": lengths_cm,
            "calibration": calibration,
        })

    # Stage 4: Ellipse fitting
    if resume and _stage_completed("ellipse_fitting"):
        logger.info("Skipping ellipse_fitting (checkpoint)")
        cp = _load_checkpoint()
        ellipse_params = cp["ellipse_fitting"]["data"]["ellipse_params"]
        fit_report = cp["ellipse_fitting"]["data"]["fit_report"]
    else:
        logger.info("Stage 4/6: Ellipse fitting")
        ellipse_params, fit_report = run_ellipse_fitting(widths_filled, lengths_cm)

        if save_intermediates:
            with open(str(rotation_dir / "ellipse_params.json"), "w") as f:
                json.dump(ellipse_params, f, indent=2, default=str)

        _save_checkpoint("ellipse_fitting", {
            "ellipse_params": ellipse_params,
            "fit_report": fit_report,
        })

    # Calibrate using weight before assembly
    if weight_kg is not None and weight_kg > 0:
        estimate_body_volume(ellipse_params, lengths_cm, weight_kg=weight_kg)

    # Stage 5: Body assembly
    if resume and _stage_completed("body_assembly"):
        logger.info("Skipping body_assembly (checkpoint)")
        cp = _load_checkpoint()
        body_data = cp["body_assembly"]["data"]
        mesh_path = body_data["mesh_path"]
        assembly_report = body_data["assembly_report"]
        mesh = trimesh.load(mesh_path) if _HAS_TRIMESH else None
    else:
        logger.info("Stage 5/6: Body assembly")
        mesh, assembly_report = run_body_assembly(
            ellipse_params, lengths_cm, primary_frames, calibration,
            weight_kg=weight_kg,
        )

        if mesh is None:
            return {
                **result,
                "error": "Body assembly failed — no mesh produced",
                "duration_seconds": time.time() - start_time,
            }

        mesh_path = str(rotation_dir / "rotation_scan_mesh.obj")
        mesh.export(mesh_path, file_type="obj")
        logger.info("Saved mesh to %s", mesh_path)

        _save_checkpoint("body_assembly", {
            "mesh_path": mesh_path,
            "assembly_report": assembly_report,
        })

    # Stage 6: VEDA validation
    if resume and _stage_completed("veda_validation"):
        logger.info("Skipping veda_validation (checkpoint)")
        cp = _load_checkpoint()
        validation_report = cp["veda_validation"]["data"]["validation_report"]
        validation_passed = cp["veda_validation"]["data"]["passed"]
    else:
        logger.info("Stage 6/6: VEDA validation")
        validation_report, validation_passed = run_validation(
            mesh, ellipse_params, lengths_cm,
            primary_frames or filtered_frames,
            calibration, ar_height_cm,
            weight_kg=weight_kg,
        )

        if save_intermediates:
            with open(str(rotation_dir / "validation_report.json"), "w") as f:
                json.dump(validation_report, f, indent=2, default=str)

        _save_checkpoint("veda_validation", {
            "validation_report": validation_report,
            "passed": validation_passed,
        })

    volume_liters, segment_volumes = estimate_body_volume(
        ellipse_params, lengths_cm, weight_kg=weight_kg
    )

    duration = time.time() - start_time

    result = {
        "success": True,
        "stage": "rotation_scan",
        "method": "rotation_scan",
        "measurement_model": calibration.get("measurement_model", "legacy_horizontal_silhouette"),
        "feature_marker_count": calibration.get("feature_marker_count", 0),
        "feature_marker_coverage": validation_report.get("feature_markers", {}).get("coverage", 0.0),
        "rotation_scan_mesh_path": mesh_path,
        "vertex_count": len(mesh.vertices) if mesh is not None else 0,
        "face_count": len(mesh.faces) if mesh is not None else 0,
        "height_cm": ar_height_cm,
        "volume_liters": round(volume_liters, 2),
        "segment_volumes": segment_volumes,
        "ellipse_params": ellipse_params,
        "validation_passed": validation_passed,
        "validation_report": validation_report,
        "duration_seconds": round(duration, 2),
        "ellipse_fit_report": fit_report,
        "assembly_report": assembly_report,
        "output_dir": str(rotation_dir),
    }

    status = "PASSED" if validation_passed else "WARN (manual review recommended)"
    logger.info("Done in %.1fs — %s", duration, status)

    return result


class RotationScanWrapper:
    def __init__(self, device: str = "cpu"):
        self.device = device

    @property
    def name(self) -> str:
        return "RotationScanWrapper"

    def check_available(self) -> bool:
        deps = rotation_scan_available()
        return all(deps.values())

    def run(self, **kwargs) -> dict:
        video_path = kwargs.get("video_path")
        output_dir = kwargs.get("output_dir")
        result = run_rotation_scan(video_path, output_dir, **kwargs)
        confidence = 0.75 if result.get("success") and result.get("validation_passed") else 0.0
        return {"result": result, "confidence": confidence}
