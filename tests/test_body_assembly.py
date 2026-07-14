"""Tests for body_assembler: ring lofting and SDF merge."""

import numpy as np
import pytest

try:
    import trimesh
    _HAS_TRIMESH = True
except ImportError:
    _HAS_TRIMESH = False


def _make_mock_pipeline_data():
    from rotationscan import SEGMENTS, RING_COUNTS

    ellipse_params = {}
    for seg in SEGMENTS:
        name = seg["name"]
        ellipse_params[name] = {
            "a": 8.0, "b": 12.0, "theta0": 0.0,
            "residual": 0.5, "success": True,
        }
        ring_count = int(RING_COUNTS.get(name, 1))
        for ri in range(ring_count):
            rn = f"{name}_ring_{ri:02d}"
            frac = (ri + 0.5) / ring_count
            a_val = 8.0 + frac * 2.0
            b_val = 12.0 - frac * 3.0
            ellipse_params[rn] = {
                "a": a_val, "b": b_val, "theta0": 0.0,
                "residual": 0.3, "success": True,
            }

    lengths_cm = {
        "foot_left": 4.0, "foot_right": 4.0,
        "shin_left": 38.0, "shin_right": 38.0,
        "thigh_left": 40.0, "thigh_right": 40.0,
        "torso_lower": 22.0, "torso_upper": 24.0,
        "neck": 8.0, "head": 22.0,
        "arm_left": 55.0, "arm_right": 55.0,
    }

    calibration = {
        "pixels_per_cm": 10.0,
        "silhouette_height_px": 1750.0,
        "mask_pixel_height": 1750.0,
        "feature_markers": {},
        "measurement_model": "test",
    }

    primary_frames = []
    for angle in [0, 90, 180, 270]:
        pose = np.zeros((33, 4))
        pose[0, :3] = [0.5, 0.1, 0.0]
        pose[7, :3] = [0.45, 0.3, 0.05]
        pose[8, :3] = [0.55, 0.3, 0.05]
        pose[11, :3] = [0.35, 0.5, 0.1]
        pose[12, :3] = [0.65, 0.5, -0.1]
        pose[23, :3] = [0.45, 0.7, 0.05]
        pose[24, :3] = [0.55, 0.7, -0.05]
        pose[25, :3] = [0.45, 0.8, 0.05]
        pose[26, :3] = [0.55, 0.8, -0.05]
        pose[27, :3] = [0.45, 0.9, 0.05]
        pose[28, :3] = [0.55, 0.9, -0.05]
        pose[29, :3] = [0.45, 0.95, 0.05]
        pose[30, :3] = [0.55, 0.95, -0.05]
        pose[:, 3] = 0.9
        lm = {"pose": pose}
        fake_bgr = np.zeros((1920, 1080, 3), dtype=np.uint8)
        primary_frames.append((angle, fake_bgr, None, lm, float(angle)))

    return ellipse_params, lengths_cm, primary_frames, calibration


@pytest.mark.skipif(not _HAS_TRIMESH, reason="trimesh not installed")
def test_body_assembly_single_component():
    from rotationscan.body_assembler import run_body_assembly

    ellipse_params, lengths_cm, primary_frames, calibration = _make_mock_pipeline_data()

    mesh, report = run_body_assembly(
        ellipse_params, lengths_cm, primary_frames, calibration
    )

    assert mesh is not None, "Body assembly returned None"
    assert report is not None, "Body assembly returned no report"
    assert mesh.is_watertight, "Mesh must be watertight"

    components = mesh.split(only_watertight=False)
    main_comp = max(components, key=lambda c: len(c.faces))
    main_faces = len(main_comp.faces)
    total_faces = len(mesh.faces)
    assert main_faces / total_faces > 0.5, (
        f"Main component only {main_faces}/{total_faces} faces"
    )

    height = mesh.vertices[:, 1].max() - mesh.vertices[:, 1].min()
    assert 100 < height < 250, f"Height {height:.1f}cm out of range"

    volume_l = abs(mesh.volume) / 1000.0
    assert 10 < volume_l < 300, f"Volume {volume_l:.1f}L out of range"

    assert len(mesh.vertices) > 100, f"Too few vertices: {len(mesh.vertices)}"
    assert len(mesh.faces) > 100, f"Too few faces: {len(mesh.faces)}"


@pytest.mark.skipif(not _HAS_TRIMESH, reason="trimesh not installed")
def test_body_assembly_with_weight():
    from rotationscan.body_assembler import run_body_assembly

    ellipse_params, lengths_cm, primary_frames, calibration = _make_mock_pipeline_data()

    mesh, report = run_body_assembly(
        ellipse_params, lengths_cm, primary_frames, calibration,
        weight_kg=80.0,
    )

    assert mesh is not None
    volume_l = abs(mesh.volume) / 1000.0
    expected_l = 80.0 / 1.04
    assert abs(volume_l - expected_l) / expected_l < 0.5, (
        f"Volume {volume_l:.1f}L too far from expected {expected_l:.1f}L"
    )
