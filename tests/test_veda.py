"""Tests for VEDA validator: feature coverage, mesh quality, scoring."""

import numpy as np
import pytest

try:
    import trimesh
    _HAS_TRIMESH = True
except ImportError:
    _HAS_TRIMESH = False


def test_feature_marker_coverage():
    from rotationscan.veda_validator import validate_feature_markers

    markers = {}
    for i in range(10):
        markers[f"torso_upper_ring_{i:02d}"] = {
            "feature": f"chest_marker_{i}",
            "segment": "torso_upper",
            "ring_index": i,
        }

    calibration = {
        "feature_markers": markers,
        "measurement_model": "test",
    }

    result = validate_feature_markers({}, calibration)
    assert result["expected_features"] == 10
    assert result["fitted_features"] == 0
    assert result["coverage"] == 0.0
    assert not result["passed"]
    assert len(result["missing"]) == 10

    ellipse_params = {}
    for i in range(7):
        ellipse_params[f"torso_upper_ring_{i:02d}"] = {
            "a": 10.0, "b": 15.0, "success": True,
        }

    result = validate_feature_markers(ellipse_params, calibration)
    assert result["fitted_features"] == 7
    assert result["coverage"] == 0.7
    assert result["passed"]
    assert len(result["fitted"]) == 7
    assert len(result["missing"]) == 3


def test_compute_mesh_quality():
    from rotationscan.veda_validator import compute_mesh_quality

    if not _HAS_TRIMESH:
        pytest.skip("trimesh not installed")

    mesh = trimesh.creation.box(extents=[10, 10, 10])

    result = compute_mesh_quality(mesh)
    assert result["watertight"]
    assert result["num_components"] == 1
    assert result["valid"]
    assert result["num_vertices"] > 4
    assert result["num_faces"] > 4


def test_score_mesh():
    from rotationscan.veda_validator import score_mesh

    report = {
        "height": {
            "height_mesh_cm": 175.0, "height_ar_cm": 175.0,
            "diff_cm": 0.0, "passed": True,
        },
        "volume": {
            "volume_liters": 80.0, "expected_liters": 80.0,
            "diff_pct": 0.0, "passed": True,
        },
        "symmetry": {
            "overall_score": 0.95, "passed": True,
        },
        "reprojection_iou": {
            "mean": 0.92, "passed": True,
        },
        "feature_markers": {
            "coverage": 0.85, "passed": True,
        },
        "mesh_quality": {
            "watertight": True, "num_components": 1, "valid": True,
        },
    }

    score, breakdown = score_mesh(report)
    assert score > 80, f"Score {score} should be high for good mesh"
    assert isinstance(breakdown, dict)
    assert "height" in breakdown
    assert "volume" in breakdown
    assert "symmetry" in breakdown
    assert "reprojection" in breakdown
    assert "features" in breakdown


def test_validate_height():
    from rotationscan.veda_validator import validate_height

    if not _HAS_TRIMESH:
        pytest.skip("trimesh not installed")

    mesh = trimesh.creation.box(extents=[30, 175, 20])

    result = validate_height(mesh, ar_height_cm=175.0, tolerance_cm=5.0)
    assert result["passed"]
    assert abs(result["height_mesh_cm"] - 175.0) < 5.0


def test_validate_volume():
    from rotationscan.veda_validator import validate_volume

    if not _HAS_TRIMESH:
        pytest.skip("trimesh not installed")

    mesh = trimesh.creation.box(extents=[30, 175, 20])
    volume_l = 30 * 175 * 20 / 1000.0

    result = validate_volume(mesh, 175.0, weight_kg=80.0, tolerance=0.5)
    expected = 80.0 / 1.04
    assert abs(result["volume_liters"] - volume_l) < 1.0

    result_bmi = validate_volume(mesh, 175.0, weight_kg=None, tolerance=0.5)
    assert result_bmi["expected_liters"] > 0
