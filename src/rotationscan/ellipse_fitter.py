import numpy as np
from . import SEGMENTS, SEGMENT_NAMES, NUM_SEGMENTS, SYMMETRY_PAIRS


def _tukey_bisquare_weights(residuals, c=4.685):
    median_abs = np.median(np.abs(residuals - np.median(residuals)))
    s = max(median_abs * 1.4826, 1e-10)
    u = residuals / (c * s)
    mask = np.abs(u) <= 1.0
    weights = np.where(mask, (1 - u**2)**2, 0.0)
    return weights


def _weighted_lstsq(A, y, weights):
    sqrt_w = np.sqrt(weights)
    Aw = A * sqrt_w[:, np.newaxis]
    yw = y * sqrt_w
    return np.linalg.lstsq(Aw, yw, rcond=None)[0]


def _cross_section_shape_metadata(widths, predicted, valid_mask, angles_deg):
    residual = np.zeros_like(predicted, dtype=float)
    if np.any(valid_mask):
        residual[valid_mask] = widths[valid_mask] - predicted[valid_mask]
    angles_rad = np.radians(angles_deg)
    coeffs = {}
    width_scale = max(float(np.nanmedian(widths[valid_mask])) if np.any(valid_mask) else 1.0, 1e-6)
    for k in (1, 2, 3):
        c = float(2.0 * np.nanmean((residual / width_scale) * np.cos(k * angles_rad)))
        d = float(2.0 * np.nanmean((residual / width_scale) * np.sin(k * angles_rad)))
        coeffs[f"cos{k}"] = round(c, 6)
        coeffs[f"sin{k}"] = round(d, 6)

    if np.any(valid_mask):
        observed = widths[valid_mask]
        pred = predicted[valid_mask]
        err_ratio = float(np.nanmedian(np.abs(observed - pred)) / width_scale)
    else:
        err_ratio = 0.0
    superellipse_n = float(np.clip(2.0 + err_ratio * 8.0, 1.6, 4.8))
    return {
        "shape_model": "ellipse_plus_low_order_fourier_width_residual",
        "superellipse_n_estimate": round(superellipse_n, 4),
        "fourier_width_coefficients": coeffs,
    }


def fit_ellipse_ransac(
    angles: np.ndarray,
    widths: np.ndarray,
    n_iterations: int = 100,
    threshold: float = 0.05,
    min_samples: int = 10,
    random_seed: int = 42,
) -> tuple[dict, float]:
    mask = ~np.isnan(widths) & (widths > 0)
    valid_angles = angles[mask]
    valid_widths = widths[mask]
    n_valid = np.sum(mask)

    if n_valid < min_samples:
        return {
            "a": 0.0, "b": 0.0, "theta0": 0.0,
            "residual": 1e6, "success": False,
            "n_outliers": n_valid,
            "n_inliers": 0,
        }, 0.0

    width_median = float(np.median(valid_widths))
    inlier_threshold = max(threshold * width_median, 0.5)
    min_samples = max(min_samples, int(n_valid * 0.3))

    theta0_candidates = np.arange(181, dtype=float)
    all_theta = np.radians(valid_angles)
    cos2_matrix = np.cos(all_theta[np.newaxis, :] - np.radians(theta0_candidates[:, np.newaxis])) ** 2

    best_n_inliers = 0
    best_params = None
    best_inlier_mask = None
    best_residual = 1e6

    rng = np.random.RandomState(random_seed)
    for _ in range(n_iterations):
        if n_valid < min_samples:
            break
        idx = rng.choice(n_valid, size=min_samples, replace=False)
        sub_angles = valid_angles[idx]
        sub_widths = valid_widths[idx]
        sub_y = sub_widths ** 2 / 4.0
        sub_t = np.radians(sub_angles)

        best_sub_res = 1e6
        best_sub_par = None
        for t0_idx, theta0_deg in enumerate(theta0_candidates):
            s_c = cos2_matrix[t0_idx, idx]
            A_c = np.column_stack([np.ones_like(s_c), s_c])
            coeffs_c = np.linalg.lstsq(A_c, sub_y, rcond=None)[0]
            c0_c, c1_c = coeffs_c
            if c0_c <= 0 or (c0_c + c1_c) <= 0:
                continue
            y_pred_c = c0_c + c1_c * s_c
            resid_c = np.sqrt(np.mean((sub_y - y_pred_c) ** 2))
            if resid_c < best_sub_res:
                best_sub_res = resid_c
                best_sub_par = (theta0_deg, c0_c, c1_c)

        if best_sub_par is None:
            continue

        theta0_deg_c, c0_c, c1_c = best_sub_par
        a_c = np.sqrt(c0_c)
        b_c = np.sqrt(c0_c + c1_c)
        if b_c < a_c:
            a_c, b_c = b_c, a_c
            theta0_deg_c = (theta0_deg_c + 90) % 180

        t0_idx = int(theta0_deg_c)
        s_all = cos2_matrix[t0_idx, :]
        predicted = np.sqrt(4.0 * (c0_c + c1_c * s_all))
        predicted = np.clip(predicted, 1e-6, None)
        residuals = np.abs(valid_widths - predicted)
        inlier_mask = residuals < inlier_threshold
        n_inliers = int(inlier_mask.sum())

        if n_inliers > best_n_inliers or (n_inliers == best_n_inliers and best_sub_res < best_residual):
            best_n_inliers = n_inliers
            best_params = (a_c, b_c, theta0_deg_c)
            best_inlier_mask = inlier_mask
            best_residual = best_sub_res

        if n_inliers > 0.8 * n_valid:
            break

    if best_params is None or best_n_inliers < min_samples:
        return {
            "a": 0.0, "b": 0.0, "theta0": 0.0,
            "residual": 1e6, "success": False,
            "n_outliers": n_valid,
            "n_inliers": 0,
        }, 0.0

    a, b, theta0 = best_params
    inlier_angles = valid_angles[best_inlier_mask]
    inlier_widths = valid_widths[best_inlier_mask]
    inlier_y = inlier_widths ** 2 / 4.0
    inlier_t = np.radians(inlier_angles)
    best_ref_res = 1e6
    ref_a, ref_b, ref_t0 = a, b, theta0
    for t0_idx, theta0_deg_ref in enumerate(theta0_candidates):
        tr = np.radians(float(theta0_deg_ref))
        sr = cos2_matrix[t0_idx, best_inlier_mask]
        Ar = np.column_stack([np.ones_like(sr), sr])
        cr = np.linalg.lstsq(Ar, inlier_y, rcond=None)[0]
        c0r, c1r = cr
        if c0r <= 0 or (c0r + c1r) <= 0:
            continue
        ypr = c0r + c1r * sr
        rr = np.sqrt(np.mean((inlier_y - ypr) ** 2))
        if rr < best_ref_res:
            best_ref_res = rr
            ref_t0, ref_c0, ref_c1 = theta0_deg_ref, c0r, c1r
            ref_a = np.sqrt(ref_c0)
            ref_b = np.sqrt(ref_c0 + ref_c1)
            if ref_b < ref_a:
                ref_a, ref_b = ref_b, ref_a
                ref_t0 = (ref_t0 + 90) % 180

    confidence = min(best_n_inliers / max(n_valid, 1), 1.0)

    return {
        "a": float(ref_a), "b": float(ref_b), "theta0": float(ref_t0),
        "residual": float(best_ref_res), "success": True,
        "n_outliers": int(n_valid - best_n_inliers),
        "n_inliers": best_n_inliers,
        "ransac_used": True,
        "ransac_iterations": n_iterations,
        "ransac_confidence": round(confidence, 4),
        "random_seed": random_seed,
    }, confidence


def fit_ellipse_to_segment(widths, angles_deg, weights=None, max_refine=3):
    mask = ~np.isnan(widths) & (widths > 0)
    if np.sum(mask) < 5:
        return {
            "a": 0.0, "b": 0.0, "theta0": 0.0,
            "residual": 1e6, "success": False,
            "per_angle_residuals": np.full(360, np.nan).tolist(),
            "confidence_mask": [False] * 360,
            "weights": [0.0] * 360,
            "n_outliers": 360,
        }

    w = widths[mask]
    theta = np.radians(angles_deg[mask])
    y = w ** 2 / 4.0

    if weights is not None:
        curr_weights = weights[mask].copy()
    else:
        curr_weights = np.ones(np.sum(mask))

    best_residual = np.inf
    best_params = None
    best_weights = None

    def _grid_search_fit(w_use):
        b_res = np.inf
        b_par = None
        for theta0_deg in range(0, 181):
            theta0_r = np.radians(float(theta0_deg))
            s = np.cos(theta - theta0_r) ** 2
            A = np.column_stack([np.ones_like(s), s])

            if w_use is not None:
                coeffs = _weighted_lstsq(A, y, w_use)
            else:
                coeffs = np.linalg.lstsq(A, y, rcond=None)[0]

            c0, c1 = coeffs
            if c0 <= 0 or (c0 + c1) <= 0:
                continue

            y_pred = c0 + c1 * s
            if w_use is not None:
                resid = np.sqrt(np.average((y - y_pred)**2, weights=w_use))
            else:
                resid = np.sqrt(np.mean((y - y_pred)**2))

            if resid < b_res:
                b_res = resid
                b_par = (theta0_deg, c0, c1)
        return b_res, b_par

    for iteration in range(max_refine + 1):
        residual, params = _grid_search_fit(curr_weights)
        if params is None:
            break

        if residual < best_residual:
            best_residual = residual
            best_params = params
            best_weights = curr_weights.copy()

        if iteration < max_refine:
            theta0_r = np.radians(float(params[0]))
            s = np.cos(theta - theta0_r) ** 2
            y_pred = params[1] + params[2] * s
            point_residuals = np.abs(y - y_pred)
            curr_weights = _tukey_bisquare_weights(point_residuals)

    if best_params is None:
        return {
            "a": 0.0, "b": 0.0, "theta0": 0.0,
            "residual": 1e6, "success": False,
            "per_angle_residuals": np.full(360, np.nan).tolist(),
            "confidence_mask": [False] * 360,
            "weights": [0.0] * 360,
            "n_outliers": 360,
        }

    theta0_deg, c0, c1 = best_params
    a = np.sqrt(c0)
    b = np.sqrt(c0 + c1)

    if b < a:
        a, b = b, a
        theta0_deg = (theta0_deg + 90) % 180

    all_angles = np.arange(360, dtype=float)
    all_theta = np.radians(all_angles)
    all_s = np.cos(all_theta - np.radians(float(theta0_deg))) ** 2
    all_y_pred = c0 + c1 * all_s
    all_w_pred = np.sqrt(all_y_pred * 4.0)

    per_angle_residuals = np.full(360, np.nan)
    per_angle_weights = np.zeros(360)
    for i in range(360):
        if i < len(angles_deg) and mask[i]:
            per_angle_residuals[i] = abs(widths[i] - all_w_pred[i])
            per_angle_weights[i] = 1.0

    confidence_mask = per_angle_residuals < 3.0
    n_outliers = int(np.sum(~confidence_mask & ~np.isnan(per_angle_residuals)))
    shape_meta = _cross_section_shape_metadata(widths, all_w_pred, mask, all_angles)

    return {
        "a": float(a),
        "b": float(b),
        "theta0": float(theta0_deg),
        "residual": float(best_residual),
        "success": True,
        "per_angle_residuals": per_angle_residuals.tolist(),
        "confidence_mask": confidence_mask.astype(float).tolist(),
        "weights": per_angle_weights.tolist(),
        "n_outliers": n_outliers,
        **shape_meta,
    }


def _cross_validate_symmetric(
    ellipse_params: dict, pair: tuple[str, str],
) -> None:
    left, right = pair
    lp = ellipse_params.get(left, {})
    rp = ellipse_params.get(right, {})

    if not lp.get("success") or not rp.get("success"):
        return

    a_diff = abs(lp.get("a", 0) - rp.get("a", 0)) / max(lp.get("a", 0.01), rp.get("a", 0.01))
    b_diff = abs(lp.get("b", 0) - rp.get("b", 0)) / max(lp.get("b", 0.01), rp.get("b", 0.01))

    if a_diff < 0.15 and b_diff < 0.15:
        avg_a = (lp["a"] + rp["a"]) / 2.0
        avg_b = (lp["b"] + rp["b"]) / 2.0
        for name in (left, right):
            p = ellipse_params[name]
            p["a"] = avg_a
            p["b"] = avg_b
            p["cross_validated"] = True
            p["symmetry_error_a"] = round(a_diff, 4)
            p["symmetry_error_b"] = round(b_diff, 4)
            p["cross_validation"] = {
                "partner": right if name == left else left,
                "a_diff_ratio": round(a_diff, 4),
                "b_diff_ratio": round(b_diff, 4),
                "averaged": True,
            }


def run_ellipse_fitting(widths_filled, lengths_cm, fit_error_threshold=2.0, use_ransac=True):
    angles = np.arange(360, dtype=float)

    all_names = list(widths_filled.keys())

    head_names = {"head"}
    arm_names = {"arm_left", "arm_right"}
    leg_names = {"thigh_left", "thigh_right", "shin_left", "shin_right"}

    ellipse_params = {}
    for name in all_names:
        w = widths_filled[name]
        if use_ransac:
            adaptive_iter = 150 if name in head_names else 100
            adaptive_thresh = 0.08 if name in arm_names else (0.06 if name in leg_names else 0.05)
            result, confidence = fit_ellipse_ransac(
                angles, w,
                n_iterations=adaptive_iter,
                threshold=adaptive_thresh,
            )
            result["ransac_confidence"] = round(confidence, 4)
        else:
            result = fit_ellipse_to_segment(w, angles)
        ellipse_params[name] = result

    for pair in SYMMETRY_PAIRS:
        _cross_validate_symmetric(ellipse_params, pair)

    for pair in SYMMETRY_PAIRS:
        left, right = pair
        for name in (left, right):
            p = ellipse_params.get(name, {})
            if p.get("success") and p.get("residual", 1e6) <= fit_error_threshold:
                continue
            other = right if name == left else left
            other_p = ellipse_params.get(other, {})
            if other_p.get("success") and other_p.get("residual", 1e6) <= fit_error_threshold:
                ellipse_params[name] = {
                    "a": other_p["a"],
                    "b": other_p["b"],
                    "theta0": other_p["theta0"],
                    "residual": other_p["residual"],
                    "success": True,
                    "fallback": f"mirrored from {other}",
                    "per_angle_residuals": other_p.get("per_angle_residuals", []),
                    "confidence_mask": other_p.get("confidence_mask", []),
                    "weights": other_p.get("weights", []),
                    "n_outliers": other_p.get("n_outliers", 0),
                    "ransac_confidence": other_p.get("ransac_confidence", 0.0),
                    "shape_model": other_p.get("shape_model", "ellipse_plus_low_order_fourier_width_residual"),
                    "superellipse_n_estimate": other_p.get("superellipse_n_estimate", 2.0),
                    "fourier_width_coefficients": other_p.get("fourier_width_coefficients", {}),
                }

    for arm_name in ("arm_left", "arm_right"):
        p = ellipse_params.get(arm_name, {})
        if p.get("success") and p.get("a", 0) < 2.0:
            ref = ellipse_params.get("torso_band_0") or ellipse_params.get("torso_upper")
            if ref and ref.get("success"):
                ref_a, ref_b = ref["a"], ref["b"]
                p["a"] = max(ref_a * 0.25, 3.0)
                p["b"] = max(ref_b * 0.25, 4.0)
                p["fallback"] = f"proportion from torso (ref: {ref_a:.1f}/{ref_b:.1f})"

    lines = ["[rotation_scan] Ellipse fitting results:"]
    for name in all_names:
        p = ellipse_params.get(name, {})
        length = lengths_cm.get(name, 0.0)
        if p.get("success"):
            fallback = p.get("fallback", "")
            fb_str = f" [{fallback}]" if fallback else ""
            n_out = p.get("n_outliers", 0)
            conf = p.get("ransac_confidence", 0.0)
            xv = " [XV]" if p.get("cross_validated") else ""
            lines.append(
                f"  {name:16s}  a={p['a']:5.2f}  b={p['b']:5.2f}  "
                f"t0={p['theta0']:3.0f}deg  resid={p['residual']:.4f}  "
                f"n={p.get('superellipse_n_estimate', 2.0):.2f}  "
                f"out={n_out}  conf={conf:.2f}  L={length:.1f}cm{fb_str}{xv}"
            )
        else:
            lines.append(f"  {name:16s}  FAILED (residual={p.get('residual', 1e6):.2f})")

    fit_report = "\n".join(lines)
    print(fit_report)

    return ellipse_params, fit_report


def estimate_body_volume(ellipse_params, lengths_cm, weight_kg=None):
    total = 0.0
    segment_volumes = {}
    for seg in SEGMENTS:
        name = seg["name"]
        L = lengths_cm.get(name, 0.0)
        p = ellipse_params.get(name, {})
        if not p.get("success"):
            continue
        a = p["a"]
        b = p["b"]
        vol = (4.0 / 3.0) * np.pi * (L / 2.0) * a * b
        vol_liters = vol / 1000.0
        segment_volumes[name] = vol_liters
        total += vol_liters

    if weight_kg is not None and weight_kg > 0 and total > 0:
        expected_liters = weight_kg / 1.04
        scale_factor = (expected_liters / total) ** 0.5
        if abs(1 - scale_factor) > 0.01:
            print(f"  volume calibration: {total:.1f}L -> {expected_liters:.1f}L "
                  f"(scale a,b by {scale_factor:.4f})")
            for name in list(segment_volumes.keys()):
                p = ellipse_params.get(name, {})
                if p.get("success"):
                    a_cal = p["a"] * scale_factor
                    b_cal = p["b"] * scale_factor
                    p["a"] = a_cal
                    p["b"] = b_cal
                    L = lengths_cm.get(name, 0.0)
                    vol = (4.0 / 3.0) * np.pi * (L / 2.0) * a_cal * b_cal
                    segment_volumes[name] = vol / 1000.0
            total = sum(segment_volumes.values())

    return total, segment_volumes
