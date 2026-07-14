"""Tests for cross_section_fitter: ring perimeter generation and lofting."""

import numpy as np
import pytest

try:
    import trimesh
    _HAS_TRIMESH = True
except ImportError:
    _HAS_TRIMESH = False


def test_generate_ring_perimeter_ellipse():
    from rotationscan.cross_section_fitter import generate_ring_perimeter

    a, b = 5.0, 10.0
    verts = generate_ring_perimeter(a, b, theta0_deg=0.0, n=2.0, num_samples=32)
    assert verts is not None
    assert verts.shape == (32, 3)

    radii = np.sqrt(verts[:, 0]**2 + verts[:, 2]**2)
    max_r = radii.max()
    min_r = radii.min()
    assert abs(max_r - b) < 0.5, f"max radius {max_r} should be ~{b}"
    assert abs(min_r - a) < 0.5, f"min radius {min_r} should be ~{a}"


def test_generate_ring_perimeter_superellipse():
    from rotationscan.cross_section_fitter import generate_ring_perimeter

    a, b = 5.0, 10.0
    ellipse = generate_ring_perimeter(a, b, 0.0, n=2.0, num_samples=32)
    superel = generate_ring_perimeter(a, b, 0.0, n=4.0, num_samples=32)

    x_super = np.abs(superel[:, 0])
    z_super = np.abs(superel[:, 2])
    x_ellipse = np.abs(ellipse[:, 0])

    diag_mask = (np.abs(superel[:, 0]) > 0.5 * b) & (np.abs(superel[:, 2]) > 0.5 * a)
    if np.any(diag_mask):
        mean_super = np.mean(np.sqrt(superel[diag_mask, 0]**2 + superel[diag_mask, 2]**2))
        mean_ellipse = np.mean(np.sqrt(ellipse[diag_mask, 0]**2 + ellipse[diag_mask, 2]**2))
        assert mean_super > mean_ellipse


def test_loft_ring_stack_basic():
    from rotationscan.cross_section_fitter import loft_ring_stack

    rings = [
        {"frac": 0.0, "a": 5.0, "b": 10.0, "theta0": 0.0, "success": True},
        {"frac": 0.33, "a": 6.0, "b": 11.0, "theta0": 0.0, "success": True},
        {"frac": 0.67, "a": 7.0, "b": 12.0, "theta0": 0.0, "success": True},
        {"frac": 1.0, "a": 8.0, "b": 13.0, "theta0": 0.0, "success": True},
    ]

    tube = loft_ring_stack(
        rings,
        segment_position=np.array([0.0, 0.0, 0.0]),
        segment_length=20.0,
        num_samples=16,
    )

    if tube is not None and _HAS_TRIMESH:
        assert tube.vertices.shape[0] >= 16 * 4
        assert tube.faces.shape[0] >= 16 * 6
        assert tube.is_watertight
        assert tube.volume > 0
    elif not _HAS_TRIMESH:
        pytest.skip("trimesh not installed")


def test_loft_ring_stack_with_gaps():
    from rotationscan.cross_section_fitter import loft_ring_stack

    rings = [
        {"frac": 0.0, "a": 5.0, "b": 10.0, "theta0": 0.0, "success": True},
        {"frac": 0.25, "a": 0.0, "b": 0.0, "theta0": 0.0, "success": False},
        {"frac": 0.5, "a": 7.0, "b": 12.0, "theta0": 0.0, "success": True},
        {"frac": 0.75, "a": 0.0, "b": 0.0, "theta0": 0.0, "success": False},
        {"frac": 1.0, "a": 8.0, "b": 13.0, "theta0": 0.0, "success": True},
    ]

    tube = loft_ring_stack(
        rings,
        segment_position=np.array([0.0, 0.0, 0.0]),
        segment_length=20.0,
        num_samples=16,
    )

    if tube is not None and _HAS_TRIMESH:
        assert tube.is_watertight
        assert tube.volume > 0
    elif not _HAS_TRIMESH:
        pytest.skip("trimesh not installed")


def test_extract_ring_params():
    from rotationscan.cross_section_fitter import extract_ring_params_from_fits
    from rotationscan import SEGMENTS

    ellipse_params = {}
    for seg in SEGMENTS:
        ellipse_params[seg["name"]] = {
            "a": 10.0, "b": 15.0, "theta0": 0.0,
            "residual": 0.5, "success": True,
        }
        ellipse_params[f"{seg['name']}_ring_00"] = {
            "a": 9.0, "b": 14.0, "theta0": 5.0,
            "residual": 0.3, "success": True,
        }

    lengths_cm = {seg["name"]: 10.0 for seg in SEGMENTS}

    result = extract_ring_params_from_fits(ellipse_params, lengths_cm)

    assert isinstance(result, dict)
    assert len(result) == len(SEGMENTS)
    for seg_name, rings in result.items():
        assert len(rings) > 0
        first = rings[0]
        assert "frac" in first
        assert "a" in first
        assert "b" in first
        if first.get("success"):
            assert first["a"] > 0


def test_fit_superellipse_n():
    from rotationscan.cross_section_fitter import fit_superellipse_n

    a, b, n_true = 5.0, 10.0, 2.5
    angles = np.arange(0, 360, dtype=float)
    theta0_deg = 30.0
    t0 = np.radians(theta0_deg)
    theta = np.radians(angles)
    ct = np.cos(theta - t0)
    st = np.sin(theta - t0)
    ct_n = np.abs(ct / a) ** n_true
    st_n = np.abs(st / b) ** n_true
    w = 2.0 * (ct_n + st_n) ** (-1.0 / n_true)

    best_n = fit_superellipse_n(w, angles, a, b, theta0_deg)
    assert abs(best_n - n_true) < 0.3, f"n={best_n} should be ~{n_true}"
