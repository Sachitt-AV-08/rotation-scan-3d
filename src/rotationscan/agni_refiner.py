import numpy as np

from . import SEGMENTS, RING_COUNTS, SYMMETRY_PAIRS


def _smooth_ring_discontinuities(ring_params_by_seg, window=3):
    import copy
    result = copy.deepcopy(ring_params_by_seg)

    for seg_name, rings in result.items():
        if len(rings) < 3:
            continue
        a_vals = np.array([r.get("a", 0) for r in rings])
        b_vals = np.array([r.get("b", 0) for r in rings])
        success_mask = np.array([r.get("success", False) for r in rings])

        if np.sum(success_mask) < 3:
            continue

        a_smooth = a_vals.copy()
        b_smooth = b_vals.copy()
        half_w = window // 2
        for i in range(len(rings)):
            start = max(0, i - half_w)
            end = min(len(rings), i + half_w + 1)
            valid = success_mask[start:end]
            if np.any(valid):
                a_smooth[i] = float(np.mean(a_vals[start:end][valid]))
                b_smooth[i] = float(np.mean(b_vals[start:end][valid]))

        for i, r in enumerate(rings):
            if success_mask[i]:
                a_orig = r.get("a", 0)
                b_orig = r.get("b", 0)
                change_a = abs(a_smooth[i] - a_orig) / max(a_orig, 0.1)
                change_b = abs(b_smooth[i] - b_orig) / max(b_orig, 0.1)
                if change_a < 0.3 and change_b < 0.3:
                    r["a"] = float(a_smooth[i])
                    r["b"] = float(b_smooth[i])
                    r["refined"] = True
    return result


def _reduce_superellipse_n(ring_params_by_seg, threshold=2.5):
    import copy
    result = copy.deepcopy(ring_params_by_seg)

    for seg_name, rings in result.items():
        for r in rings:
            residual = r.get("residual", 0)
            n = r.get("superellipse_n_estimate", 2.0)
            if residual > threshold and n > 2.0:
                reduced = max(2.0, n - 0.5 * (residual - threshold))
                r["superellipse_n_estimate"] = round(reduced, 4)
    return result


def _symmetry_enforce(ring_params_by_seg, ellipse_params):
    import copy
    result = copy.deepcopy(ring_params_by_seg)

    for left, right in SYMMETRY_PAIRS:
        left_p = ellipse_params.get(left, {})
        right_p = ellipse_params.get(right, {})
        left_res = left_p.get("residual", 1e6)
        right_res = right_p.get("residual", 1e6)

        if left_res > 0.5 and right_res > 0.5:
            better = left if left_res <= right_res else right
            worse = right if better == left else left
            if worse in result and better in result:
                result[worse] = copy.deepcopy(result[better])
                for r in result[worse]:
                    r["symmetry_applied"] = True

    return result


def propose_candidates(mesh, ellipse_params, ring_params_by_seg, calibration, report=None):
    candidates = []

    smooth_params = _smooth_ring_discontinuities(ring_params_by_seg)
    candidates.append({
        "description": "Smooth ring-to-ring a/b discontinuities (window=3)",
        "modified_ring_params": smooth_params,
        "expected_improvement": "Reduce surface noise, improve tube smoothness",
    })

    reduced_n = _reduce_superellipse_n(ring_params_by_seg)
    candidates.append({
        "description": "Reduce superellipse n for rings with residual > 2.5cm",
        "modified_ring_params": reduced_n,
        "expected_improvement": "Avoid exaggerated non-elliptical shapes from noisy data",
    })

    sym_params = _symmetry_enforce(ring_params_by_seg, ellipse_params)
    candidates.append({
        "description": "Enforce left-right symmetry for paired segments",
        "modified_ring_params": sym_params,
        "expected_improvement": "Fix asymmetric artifacts in limb cross-sections",
    })

    combined = _smooth_ring_discontinuities(ring_params_by_seg)
    combined = _reduce_superellipse_n(combined)
    combined = _symmetry_enforce(combined, ellipse_params)
    candidates.append({
        "description": "Combined: smooth + reduce n + symmetry",
        "modified_ring_params": combined,
        "expected_improvement": "Aggregate fix for common failure modes",
    })

    return candidates
