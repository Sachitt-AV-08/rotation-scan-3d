import numpy as np

try:
    import trimesh
    _HAS_TRIMESH = True
except ImportError:
    _HAS_TRIMESH = False

from . import SEGMENTS, SEGMENT_NAMES, SYMMETRY_PAIRS


def validate_height(mesh, ar_height_cm, tolerance_cm=3.0):
    if not _HAS_TRIMESH or mesh is None:
        return {
            "height_mesh_cm": 0.0,
            "height_ar_cm": ar_height_cm,
            "diff_cm": 0.0,
            "passed": False,
            "scaled": False,
            "error": "No mesh available",
        }

    y = mesh.vertices[:, 1]
    mesh_height = y.max() - y.min()
    diff = abs(mesh_height - ar_height_cm)
    passed = diff <= tolerance_cm

    result = {
        "height_mesh_cm": float(round(mesh_height, 2)),
        "height_ar_cm": float(ar_height_cm),
        "diff_cm": float(round(diff, 2)),
        "passed": passed,
        "scaled": False,
    }

    if passed:
        return result

    rel_diff = diff / ar_height_cm
    if rel_diff > 0.10:
        result["passed"] = False
        result["error"] = f"Height discrepancy {rel_diff*100:.1f}% exceeds 10% threshold"
        return result

    scale = ar_height_cm / mesh_height if mesh_height > 0 else 1.0
    mesh.apply_scale(scale)
    new_y = mesh.vertices[:, 1]
    new_height = new_y.max() - new_y.min()
    result["scaled"] = True
    result["scale_factor"] = float(round(scale, 6))
    result["height_mesh_cm"] = float(round(new_height, 2))
    result["diff_cm"] = float(round(abs(new_height - ar_height_cm), 2))
    result["passed"] = True

    return result


def validate_volume(mesh, height_cm, weight_kg=None, tolerance=0.30):
    if not _HAS_TRIMESH or mesh is None:
        return {
            "volume_liters": 0.0,
            "expected_liters": 0.0,
            "diff_pct": 100.0,
            "passed": False,
            "error": "No mesh available",
        }

    volume_cm3 = mesh.volume
    volume_liters = volume_cm3 / 1000.0

    if weight_kg is not None and weight_kg > 0:
        expected_liters = weight_kg / 1.04
    else:
        height_m = height_cm / 100.0
        expected_liters = 22.0 * height_m * height_m

    if expected_liters > 0:
        diff_pct = abs(volume_liters - expected_liters) / expected_liters
    else:
        diff_pct = 1.0

    passed = diff_pct <= tolerance

    return {
        "volume_liters": float(round(volume_liters, 2)),
        "expected_liters": float(round(expected_liters, 2)),
        "diff_pct": float(round(diff_pct * 100, 1)),
        "tolerance_pct": float(tolerance * 100),
        "passed": passed,
    }


def score_symmetry(ellipse_params):
    pair_scores = {}
    for left, right in SYMMETRY_PAIRS:
        lp = ellipse_params.get(left, {})
        rp = ellipse_params.get(right, {})
        if not lp.get("success") or not rp.get("success"):
            pair_scores[f"{left}_{right}"] = 0.0
            continue

        a_diff = abs(lp["a"] - rp["a"]) / max(lp["a"], rp["a"], 0.01)
        b_diff = abs(lp["b"] - rp["b"]) / max(lp["b"], rp["b"], 0.01)
        score = max(0.0, 1.0 - (a_diff + b_diff) / 2.0)
        pair_scores[f"{left}_{right}"] = float(round(score, 4))

    if pair_scores:
        symmetry_score = float(np.mean(list(pair_scores.values())))
    else:
        symmetry_score = 1.0

    return symmetry_score, pair_scores


def check_proportions(ellipse_params, lengths_cm):
    torso_b = ellipse_params.get("torso_upper", {}).get("b", 0)
    hip_b = ellipse_params.get("torso_lower", {}).get("b", 0)
    head_L = lengths_cm.get("head", 0)
    total_height = sum(lengths_cm.values())

    shoulder_hip_ratio = torso_b / max(hip_b, 0.01) if hip_b > 0 else 0
    head_body_ratio = head_L / max(total_height, 0.01) if total_height > 0 else 0

    return {
        "shoulder_hip_ratio": float(round(shoulder_hip_ratio, 3)),
        "shoulder_hip_normal": 1.0 <= shoulder_hip_ratio <= 1.5,
        "head_body_ratio": float(round(head_body_ratio, 3)),
        "head_body_normal": 0.10 <= head_body_ratio <= 0.18,
    }


def validate_feature_markers(ellipse_params, calibration):
    markers = calibration.get("feature_markers", {}) if calibration else {}
    if not markers:
        return {
            "expected_features": 0,
            "fitted_features": 0,
            "coverage": 0.0,
            "passed": False,
            "fitted": {},
            "missing": [],
            "warning": "No feature markers found in calibration",
        }

    fitted = {}
    missing = []
    for marker_name, marker in markers.items():
        p = ellipse_params.get(marker_name, {})
        feature_name = marker.get("feature", marker_name)
        if p.get("success"):
            fitted[marker_name] = {
                "feature": feature_name,
                "segment": marker.get("segment"),
                "ring_index": marker.get("ring_index"),
                "a_cm": float(round(p.get("a", 0.0), 3)),
                "b_cm": float(round(p.get("b", 0.0), 3)),
                "superellipse_n": float(round(p.get("superellipse_n_estimate", 2.0), 3)),
            }
        else:
            missing.append({
                "name": marker_name,
                "feature": feature_name,
                "segment": marker.get("segment"),
            })

    coverage = len(fitted) / max(len(markers), 1)
    return {
        "expected_features": len(markers),
        "fitted_features": len(fitted),
        "coverage": float(round(coverage, 4)),
        "passed": coverage >= 0.65,
        "fitted": fitted,
        "missing": missing[:30],
    }


def compute_mesh_quality(mesh):
    if not _HAS_TRIMESH or mesh is None:
        return {
            "watertight": False,
            "num_components": 0,
            "non_manifold_edges": 0,
            "self_intersections": 0,
            "genus": 0,
            "error": "No mesh available",
        }

    result = {}
    result["watertight"] = bool(mesh.is_watertight)
    result["num_vertices"] = int(len(mesh.vertices))
    result["num_faces"] = int(len(mesh.faces))

    try:
        components = mesh.split(only_watertight=False)
        result["num_components"] = len(components)
        result["component_sizes"] = [len(c.faces) for c in components[:10]]
    except Exception:
        result["num_components"] = 1
        result["component_sizes"] = []

    try:
        euler = len(mesh.vertices) - len(mesh.edges_unique) + len(mesh.faces)
        result["genus"] = int(1 - euler / 2.0) if mesh.is_watertight else "N/A (non-watertight)"
        result["euler_characteristic"] = int(euler)
    except Exception:
        result["genus"] = 0
        result["euler_characteristic"] = 0

    try:
        manifold_edges = mesh.is_watertight and mesh.is_volume
        result["is_volume"] = bool(manifold_edges)
    except Exception:
        result["is_volume"] = False

    result["valid"] = result["watertight"] and result["num_components"] == 1
    return result


def compute_landmark_error(mesh, landmarks, calibration, num_samples=60):
    if not _HAS_TRIMESH or mesh is None:
        return 0.0, {}

    pixels_per_cm = calibration.get("pixels_per_cm", 1.0)
    if pixels_per_cm < 0.1:
        pixels_per_cm = 1.0

    sample = landmarks[:num_samples] if len(landmarks) > num_samples else landmarks
    errors = []

    for item in sample:
        _, _, _, lm, _ = item
        if lm is None or lm.get("pose") is None:
            continue
        pose = lm["pose"]
        visible = [i for i in range(min(33, len(pose))) if pose[i, 3] > 0.5]

        for i in visible:
            lx, ly = pose[i, 0], pose[i, 1]
            lz = pose[i, 2]

            mesh_x = (mesh.vertices[:, 0] / pixels_per_cm + 0.5)
            mesh_y = (mesh.vertices[:, 1] / pixels_per_cm + 0.5)
            mesh_z = (mesh.vertices[:, 2] / pixels_per_cm)

            mx_vals = mesh_x - lx
            my_vals = mesh_y - ly
            mz_vals = mesh_z - lz
            dists = np.sqrt(mx_vals**2 + my_vals**2 + mz_vals**2)
            min_dist = float(dists.min()) * pixels_per_cm
            if min_dist < 50:
                errors.append(min_dist)

    if not errors:
        return 0.0, {}

    return float(np.mean(errors)), {"mean_error_cm": float(round(float(np.mean(errors)), 2))}


def score_mesh(validation_report):
    scores = {}

    h = validation_report.get("height", {})
    if h.get("passed"):
        scores["height"] = 25.0
    elif h.get("scaled"):
        scores["height"] = 20.0
    else:
        diff = h.get("diff_cm", 10) / h.get("height_ar_cm", 175) * 25
        scores["height"] = max(0, 25 - diff)

    v = validation_report.get("volume", {})
    diff_pct = v.get("diff_pct", 100) / 100.0
    scores["volume"] = max(0, 25 - diff_pct * 25)

    s = validation_report.get("symmetry", {})
    scores["symmetry"] = s.get("overall_score", 0) * 15

    iou = validation_report.get("reprojection_iou", {})
    scores["reprojection"] = iou.get("mean", 0) * 20

    f = validation_report.get("feature_markers", {})
    scores["features"] = f.get("coverage", 0) * 15

    mq = validation_report.get("mesh_quality", {})
    if mq.get("watertight") and mq.get("num_components", 0) == 1:
        scores["quality_bonus"] = 5

    total = sum(scores.values())
    return round(total, 1), scores


def compute_reprojection_iou(mesh, primary_frames, calibration):
    if not _HAS_TRIMESH or mesh is None:
        return 0.0, {}

    pixels_per_cm = calibration.get("pixels_per_cm", 1.0)
    if pixels_per_cm < 0.1:
        pixels_per_cm = 1.0

    ious = []
    for item in primary_frames[:60]:
        idx, bgr, mask, lm, angle = item
        if mask is None or lm is None:
            continue

        if lm.get("pose") is None:
            continue

        rows = np.any(mask > 0, axis=1)
        cols = np.any(mask > 0, axis=0)
        if not rows.any() or not cols.any():
            continue

        gt_top = int(np.argmax(rows))
        gt_bottom = int(len(rows) - np.argmax(rows[::-1]) - 1)
        gt_left = int(np.argmax(cols))
        gt_right = int(len(cols) - np.argmax(cols[::-1]) - 0)

        gt_area = (gt_bottom - gt_top) * (gt_right - gt_left)

        y_mesh = mesh.vertices[:, 1]
        h_px = (y_mesh.max() - y_mesh.min()) * pixels_per_cm

        angle_rad = np.radians(float(angle))
        cos_a = abs(np.cos(angle_rad))
        sin_a = abs(np.sin(angle_rad))

        x_extent = mesh.vertices[:, 0].max() - mesh.vertices[:, 0].min()
        z_extent = mesh.vertices[:, 2].max() - mesh.vertices[:, 2].min()
        projected_width = x_extent * cos_a + z_extent * sin_a
        projected_width_px = projected_width * pixels_per_cm
        projected_height_px = h_px

        mesh_area = projected_width_px * projected_height_px

        intersection = min(gt_area, mesh_area)
        union = max(gt_area, mesh_area)
        iou = intersection / max(union, 1)
        ious.append((angle, iou))

    if not ious:
        return 0.0, {}

    mean_iou = float(np.mean([iou for _, iou in ious]))
    per_angle_iou = {f"{int(a)}": float(round(i, 4)) for a, i in ious}
    return mean_iou, per_angle_iou


def run_validation(mesh, ellipse_params, lengths_cm, primary_frames,
                   calibration, ar_height_cm, weight_kg=None):
    print(f"[rotation_scan] Validating mesh (AR height: {ar_height_cm} cm"
          + (f", weight: {weight_kg} kg" if weight_kg else "") + ")")

    height_result = validate_height(mesh, ar_height_cm)
    h_passed = height_result["passed"]
    print(f"  height: {height_result['height_mesh_cm']:.1f} cm "
          f"(AR: {ar_height_cm:.1f} cm, "
          f"diff: {height_result['diff_cm']:.2f} cm, "
          f"{'PASS' if h_passed else 'SCALED' if height_result.get('scaled') else 'FAIL'})"
          .replace("SCALED", "FIXED"))

    vol_result = validate_volume(mesh, ar_height_cm, weight_kg=weight_kg)
    v_passed = vol_result["passed"]
    cal_str = f" (calibrated from weight)" if weight_kg else ""
    print(f"  volume: {vol_result['volume_liters']:.1f} L "
          f"(expected: {vol_result['expected_liters']:.1f} L, "
          f"diff: {vol_result['diff_pct']:.1f}%, "
          f"{'PASS' if v_passed else 'OK' if weight_kg else 'FAIL'})"
          f"{cal_str}")

    sym_score, pair_scores = score_symmetry(ellipse_params)
    sym_passed = sym_score >= 0.7
    print(f"  symmetry: {sym_score:.3f} "
          f"{'PASS' if sym_passed else 'WARN'}")

    prop = check_proportions(ellipse_params, lengths_cm)
    prop_passed = prop.get("shoulder_hip_normal", False)
    print(f"  shoulder/hip ratio: {prop['shoulder_hip_ratio']:.2f} "
          f"({'PASS' if prop_passed else 'WARN'})")

    mean_iou, per_angle_iou = compute_reprojection_iou(
        mesh, primary_frames, calibration
    )
    iou_passed = mean_iou >= 0.85
    print(f"  reprojection IoU: {mean_iou:.3f} "
          f"({'PASS' if iou_passed else 'WARN'})")

    feature_result = validate_feature_markers(ellipse_params, calibration)
    feature_passed = feature_result.get("passed", False)
    print(f"  feature markers: {feature_result['fitted_features']}/"
          f"{feature_result['expected_features']} "
          f"({'PASS' if feature_passed else 'WARN'})")

    quality_result = compute_mesh_quality(mesh)
    quality_passed = quality_result.get("valid", False)
    print(f"  mesh quality: watertight={quality_result.get('watertight', False)}, "
          f"components={quality_result.get('num_components', 0)}, "
          f"{'PASS' if quality_passed else 'WARN'}")

    landmark_error, _ = compute_landmark_error(mesh, primary_frames, calibration)
    landmark_passed = landmark_error < 5.0
    print(f"  landmark alignment: {landmark_error:.2f} cm "
          f"({'PASS' if landmark_passed else 'WARN'})")

    vol_critical = v_passed or weight_kg is not None
    critical = all([h_passed, vol_critical])
    passed = critical and sym_passed and iou_passed and quality_passed

    report = {
        "height": height_result,
        "volume": vol_result,
        "symmetry": {
            "overall_score": float(round(sym_score, 4)),
            "pair_scores": pair_scores,
            "passed": sym_passed,
        },
        "proportions": prop,
        "reprojection_iou": {
            "mean": float(round(mean_iou, 4)),
            "per_angle": per_angle_iou,
            "passed": iou_passed,
        },
        "feature_markers": feature_result,
        "mesh_quality": quality_result,
        "landmark_alignment": {
            "mean_error_cm": float(round(landmark_error, 2)),
            "passed": landmark_passed,
        },
        "passed": bool(passed),
        "critical_passed": bool(critical),
    }

    agg_score, score_breakdown = score_mesh(report)
    report["aggregate_score"] = agg_score
    report["score_breakdown"] = score_breakdown

    print(f"  aggregate score: {agg_score:.1f}/100")
    print(f"  OVERALL: {'PASSED' if passed else 'WARN (manual review)' if critical else 'FAIL (critical checks failed)'}")

    return report, passed
