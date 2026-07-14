import numpy as np
from . import (
    SEGMENTS, SEGMENT_NAMES, NUM_SEGMENTS, SYMMETRY_PAIRS,
    RING_COUNTS, FEATURE_LABELS,
)


def get_segment_midpoint(landmarks, seg_idx):
    if landmarks is None:
        return None
    pose = landmarks.get("pose")
    if pose is None:
        return None

    seg = SEGMENTS[seg_idx]
    indices = seg.get("midpoint_landmarks", seg.get("landmarks", []))

    valid = [i for i in indices if i < len(pose) and pose[i, 3] > 0.5]
    if len(valid) < 2:
        return None

    x = np.mean([pose[i, 0] for i in valid])
    y = np.mean([pose[i, 1] for i in valid])
    return (x, y)


def get_segment_length(landmarks, seg_idx, image_height=1920, pixels_per_cm=None):
    if landmarks is None:
        return None

    seg = SEGMENTS[seg_idx]
    ltype = seg.get("length_type", "path")
    name = seg.get("name", "")

    if name in ("torso_upper", "torso_lower"):
        pose = landmarks.get("pose")
        if pose is None or len(pose) < 25:
            return None
        needed = [11, 12, 23, 24]
        if any(pose[i, 3] <= 0.5 for i in needed):
            return None
        shoulder_y = (pose[11, 1] + pose[12, 1]) / 2.0
        hip_y = (pose[23, 1] + pose[24, 1]) / 2.0
        torso_px = abs(hip_y - shoulder_y) * image_height
        return torso_px * (0.55 if name == "torso_upper" else 0.45)

    if ltype == "ar_residual":
        return None

    if ltype == "vertical":
        pose = landmarks.get("pose")
        if pose is None:
            return None
        top_idx = seg.get("length_top", [])
        bot_idx = seg.get("length_bot", [])
        top_valid = [i for i in top_idx if i < len(pose) and pose[i, 3] > 0.5]
        bot_valid = [i for i in bot_idx if i < len(pose) and pose[i, 3] > 0.5]
        if len(top_valid) < 1 or len(bot_valid) < 1:
            return None
        top_y = np.mean([pose[i, 1] for i in top_valid])
        bot_y = np.mean([pose[i, 1] for i in bot_valid])
        return abs(bot_y - top_y) * image_height

    if ltype == "euclidean_3d":
        world = landmarks.get("world_pose")
        if world is None:
            return None
        top_idx = seg.get("length_top", [])
        bot_idx = seg.get("length_bot", [])
        top_valid = [i for i in top_idx if i < len(world)]
        bot_valid = [i for i in bot_idx if i < len(world)]
        if len(top_valid) < 1 or len(bot_valid) < 1:
            return None
        top_pos = np.mean([world[i, :3] for i in top_valid], axis=0)
        bot_pos = np.mean([world[i, :3] for i in bot_valid], axis=0)
        dist_m = float(np.linalg.norm(top_pos - bot_pos))
        if pixels_per_cm is not None and pixels_per_cm > 0:
            return dist_m * 100.0 * pixels_per_cm
        return dist_m * 100.0

    pose = landmarks.get("pose")
    if pose is None:
        return None
    indices = seg.get("landmarks", [])
    valid = [i for i in indices if i < len(pose) and pose[i, 3] > 0.5]
    if len(valid) < 2:
        return None
    length = 0.0
    for i in range(len(valid) - 1):
        dx = pose[valid[i], 0] - pose[valid[i+1], 0]
        dy = pose[valid[i], 1] - pose[valid[i+1], 1]
        length += np.sqrt(dx**2 + dy**2)
    return length * image_height


def measure_apparent_width(mask, midpoint, band_rows=3):
    if mask is None or midpoint is None:
        return None

    h, w = mask.shape[:2]
    mx, my = midpoint

    y_center = int(my * h)
    y_center = np.clip(y_center, 0, h - 1)

    half_band = max(1, band_rows // 2)
    y_start = max(0, y_center - half_band)
    y_end = min(h, y_center + half_band + 1)

    widths = []
    for y in range(y_start, y_end):
        row = mask[y, :]
        fg_indices = np.where(row > 0)[0]
        if len(fg_indices) >= 2:
            width_px = fg_indices[-1] - fg_indices[0]
            if 0.01 * w <= width_px <= 0.7 * w:
                widths.append(width_px)

    if len(widths) < 1:
        return None

    return float(np.median(widths))


def _pose_point(pose, idx, min_visibility=0.5):
    if pose is None or idx >= len(pose) or pose[idx, 3] < min_visibility:
        return None
    return np.array([float(pose[idx, 0]), float(pose[idx, 1])], dtype=float)


def _mean_pose_point(pose, indices, min_visibility=0.5):
    pts = [_pose_point(pose, i, min_visibility=min_visibility) for i in indices]
    pts = [p for p in pts if p is not None]
    if not pts:
        return None
    return np.mean(pts, axis=0)


def _segment_axis_points(lm, seg_idx):
    if lm is None or lm.get("pose") is None:
        return None, None
    pose = lm["pose"]
    name = SEGMENTS[seg_idx]["name"]

    shoulders = _mean_pose_point(pose, [11, 12])
    hips = _mean_pose_point(pose, [23, 24])
    torso_mid = None
    if shoulders is not None and hips is not None:
        torso_mid = shoulders * 0.52 + hips * 0.48

    if name == "head":
        top = _mean_pose_point(pose, [7, 8, 9, 10])
        nose = _pose_point(pose, 0)
        if top is not None and nose is not None:
            return top, nose
    if name == "neck":
        jaw = _mean_pose_point(pose, [7, 8, 9, 10])
        if shoulders is not None and jaw is not None:
            return shoulders, jaw
    if name == "torso_upper" and shoulders is not None and torso_mid is not None:
        return shoulders, torso_mid
    if name == "torso_lower" and torso_mid is not None and hips is not None:
        return torso_mid, hips

    endpoint_map = {
        "arm_left": ([11], [15]),
        "arm_right": ([12], [16]),
        "thigh_left": ([23], [25]),
        "thigh_right": ([24], [26]),
        "shin_left": ([25], [27]),
        "shin_right": ([26], [28]),
        "foot_left": ([27], [31]),
        "foot_right": ([28], [32]),
    }
    if name in endpoint_map:
        a_idx, b_idx = endpoint_map[name]
        return _mean_pose_point(pose, a_idx), _mean_pose_point(pose, b_idx)

    seg = SEGMENTS[seg_idx]
    return (
        _mean_pose_point(pose, seg.get("length_top", seg.get("landmarks", []))),
        _mean_pose_point(pose, seg.get("length_bot", seg.get("landmarks", []))),
    )


def measure_local_width(mask, center_norm, axis_norm, band_px=2, max_search_frac=0.36):
    if mask is None or center_norm is None or axis_norm is None:
        return None
    h, w = mask.shape[:2]
    cx = float(center_norm[0]) * w
    cy = float(center_norm[1]) * h
    axis = np.array(axis_norm, dtype=float)
    if not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-6:
        axis = np.array([0.0, 1.0])
    axis = axis / max(np.linalg.norm(axis), 1e-6)
    width_axis = np.array([-axis[1], axis[0]], dtype=float)

    max_len = int(max(12, max_search_frac * max(w, h)))
    samples = np.arange(-max_len, max_len + 1)
    support = np.zeros(len(samples), dtype=float)

    tangent = axis
    for offset in range(-band_px, band_px + 1):
        xs = cx + samples * width_axis[0] + offset * tangent[0]
        ys = cy + samples * width_axis[1] + offset * tangent[1]
        xi = np.rint(xs).astype(int)
        yi = np.rint(ys).astype(int)
        valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        hit = np.zeros(len(samples), dtype=float)
        hit[valid] = (mask[yi[valid], xi[valid]] > 0).astype(float)
        support += hit

    foreground = support >= max(1, band_px)
    if not np.any(foreground):
        return None

    center_idx = max_len
    runs = []
    i = 0
    while i < len(foreground):
        if not foreground[i]:
            i += 1
            continue
        start = i
        while i + 1 < len(foreground) and foreground[i + 1]:
            i += 1
        end = i
        runs.append((start, end))
        i += 1

    if not runs:
        return None
    run = min(runs, key=lambda r: 0 if r[0] <= center_idx <= r[1] else min(abs(r[0] - center_idx), abs(r[1] - center_idx)))
    width_px = run[1] - run[0] + 1
    if width_px < 2 or width_px > max_search_frac * max(w, h) * 2:
        return None
    return float(width_px)


def _ring_key(segment_name, ring_idx):
    return f"{segment_name}_ring_{ring_idx:02d}"


def _ring_feature_label(segment_name, ring_idx):
    labels = FEATURE_LABELS.get(segment_name, [])
    if ring_idx < len(labels):
        return labels[ring_idx]
    return _ring_key(segment_name, ring_idx)


def _measure_segment_rings(mask, lm, seg_idx):
    start, end = _segment_axis_points(lm, seg_idx)
    if start is None or end is None:
        return []
    seg_name = SEGMENTS[seg_idx]["name"]
    count = int(RING_COUNTS.get(seg_name, 1))
    axis = end - start
    if np.linalg.norm(axis) < 1e-6:
        return []

    results = []
    for ring_idx in range(count):
        frac = (ring_idx + 0.5) / count
        center = start + frac * axis
        width = measure_local_width(mask, center, axis)
        if width is not None:
            results.append((_ring_key(seg_name, ring_idx), width, center, frac))
    return results


def _feature_marker(segment_name, ring_idx, center=None, frac=None):
    return {
        "segment": segment_name,
        "ring_index": int(ring_idx),
        "feature": _ring_feature_label(segment_name, ring_idx),
        "fraction": float(frac if frac is not None else (ring_idx + 0.5) / max(RING_COUNTS.get(segment_name, 1), 1)),
        "center_norm": [float(center[0]), float(center[1])] if center is not None else None,
        "measurement": "local_bone_perpendicular_connected_component",
    }


def _compute_per_frame_depth_scale(primary_frames):
    depths = []
    for item in primary_frames:
        _, _, _, lm, angle = item
        if lm is None or lm.get("pose") is None:
            continue
        pose = lm["pose"]
        if len(pose) < 25:
            continue
        lz = pose[23, 2]
        rz = pose[24, 2]
        if np.isnan(lz) or np.isnan(rz):
            continue
        depths.append(((lz + rz) / 2.0, float(angle)))

    if len(depths) < 10:
        return {}, 0.0

    all_depths = [d[0] for d in depths]
    base_depth = float(np.median(all_depths))
    if abs(base_depth) < 0.001:
        return {}, 0.0

    depth_scales = {}
    for d_val, angle in depths:
        deg = int(round(angle)) % 360
        correction = base_depth / d_val if d_val != 0 else 1.0
        correction = np.clip(correction, 0.85, 1.15)
        depth_scales[deg] = float(correction)

    return depth_scales, base_depth


def _measure_torso_bands(mask, lm, num_bands=6):
    if mask is None or lm is None or lm.get("pose") is None:
        return []

    pose = lm["pose"]
    if len(pose) < 25:
        return []

    if pose[11, 3] < 0.5 or pose[12, 3] < 0.5:
        return []
    shoulder_y = (pose[11, 1] + pose[12, 1]) / 2.0

    if pose[23, 3] < 0.5 or pose[24, 3] < 0.5:
        return []
    hip_y = (pose[23, 1] + pose[24, 1]) / 2.0

    if hip_y <= shoulder_y:
        return []

    results = []
    for i in range(num_bands):
        frac = (i + 0.5) / num_bands
        y_norm = shoulder_y + frac * (hip_y - shoulder_y)
        mp = (0.5, y_norm)
        w = measure_apparent_width(mask, mp)
        if w is not None:
            results.append((f"torso_band_{i}", w))

    return results


def _interpolate_torso_width(mask, lm, y_norm):
    n_bands = 6
    bands = _measure_torso_bands(mask, lm, num_bands=n_bands)
    if len(bands) < 2:
        return None

    band_data = []
    for name, w_px in bands:
        idx = int(name.split("_")[-1])
        band_data.append((idx, w_px))
    band_data.sort()

    if not band_data:
        return None

    pose = lm.get("pose")
    if pose is None or len(pose) < 25:
        return None
    if pose[11, 3] < 0.5 or pose[12, 3] < 0.5 or pose[23, 3] < 0.5 or pose[24, 3] < 0.5:
        return None
    shoulder_y = (pose[11, 1] + pose[12, 1]) / 2.0
    hip_y = (pose[23, 1] + pose[24, 1]) / 2.0
    if hip_y <= shoulder_y:
        return None
    torso_h = hip_y - shoulder_y

    band_ys = []
    band_ws = []
    for idx, w_px in band_data:
        band_y = shoulder_y + (idx + 0.5) / n_bands * torso_h
        band_ys.append(band_y)
        band_ws.append(w_px)

    if y_norm < band_ys[0]:
        return float(band_ws[0])
    if y_norm > band_ys[-1]:
        return float(band_ws[-1])

    for i in range(len(band_ys) - 1):
        if band_ys[i] <= y_norm <= band_ys[i + 1]:
            if abs(band_ys[i + 1] - band_ys[i]) < 1e-6:
                return float(band_ws[i])
            frac = (y_norm - band_ys[i]) / (band_ys[i + 1] - band_ys[i])
            return float(band_ws[i] + frac * (band_ws[i + 1] - band_ws[i]))

    return float(band_ws[-1])


def _measure_arm_width(mask, lm, seg_idx):
    mp = get_segment_midpoint(lm, seg_idx)
    if mp is None:
        return None
    mx, my = mp

    full_w = measure_apparent_width(mask, mp)
    if full_w is None:
        return None

    torso_w = _interpolate_torso_width(mask, lm, my)
    if torso_w is None:
        return full_w

    arm_w = max(0.0, (full_w - torso_w) / 2.0)
    return arm_w


def track_segments_across_frames(primary_frames, supplementary_frames, subject_height_cm):
    primary_by_angle = {}
    for item in primary_frames:
        idx, bgr, mask, lm, angle = item
        deg = int(round(angle)) % 360
        primary_by_angle[deg] = (mask, lm)

    supp_by_angle = {}
    for item in supplementary_frames:
        idx, bgr, mask, lm, angle = item
        deg = int(round(angle)) % 360
        if deg not in supp_by_angle:
            supp_by_angle[deg] = []
        supp_by_angle[deg].append((mask, lm))

    mask_pixel_height = _estimate_silhouette_height(primary_frames)
    if mask_pixel_height is None or mask_pixel_height < 10:
        mask_pixel_height = _fallback_calibration(primary_frames)

    pixels_per_cm = mask_pixel_height / subject_height_cm if subject_height_cm > 0 else 1.0
    if pixels_per_cm < 1.0:
        pixels_per_cm = 1.0

    depth_scales, base_depth = _compute_per_frame_depth_scale(primary_frames)
    if depth_scales:
        print(f"  depth scale correction active ({len(depth_scales)} frames, base_depth={base_depth:.4f})")

    TORSO_BAND_NAMES = [f"torso_band_{i}" for i in range(6)]
    RING_NAMES = [
        _ring_key(seg["name"], ring_idx)
        for seg in SEGMENTS
        for ring_idx in range(int(RING_COUNTS.get(seg["name"], 1)))
    ]
    all_seg_names = [s["name"] for s in SEGMENTS] + TORSO_BAND_NAMES + RING_NAMES
    feature_markers = {
        _ring_key(seg["name"], ring_idx): _feature_marker(seg["name"], ring_idx)
        for seg in SEGMENTS
        for ring_idx in range(int(RING_COUNTS.get(seg["name"], 1)))
    }

    widths_raw = {name: [] for name in all_seg_names}
    widths_angles = {name: [] for name in all_seg_names}
    lengths_per_seg = {s["name"]: [] for s in SEGMENTS}
    torso_band_lengths = {f"torso_band_{i}": [] for i in range(6)}

    for deg in range(360):
        mask, lm = primary_by_angle.get(deg, (None, None))

        scale_correction = depth_scales.get(deg, 1.0)
        effective_px_per_cm = pixels_per_cm * scale_correction

        if mask is None or lm is None:
            for name in all_seg_names:
                widths_raw[name].append(None)
                widths_angles[name].append(float(deg))
            continue

        supp_measurements = {name: [] for name in all_seg_names}
        for s_mask, s_lm in supp_by_angle.get(deg, []):
            for seg_idx, seg in enumerate(SEGMENTS):
                sname = seg["name"]
                start, end = _segment_axis_points(s_lm, seg_idx)
                w = None
                if start is not None and end is not None:
                    w = measure_local_width(s_mask, (start + end) * 0.5, end - start)
                if w is None:
                    if sname in ("arm_left", "arm_right"):
                        w = _measure_arm_width(s_mask, s_lm, seg_idx)
                    else:
                        mp = get_segment_midpoint(s_lm, seg_idx)
                        w = measure_apparent_width(s_mask, mp) if mp is not None else None
                if w is not None:
                    supp_measurements[sname].append(w)
                for ring_name, ring_w, ring_center, ring_frac in _measure_segment_rings(s_mask, s_lm, seg_idx):
                    supp_measurements[ring_name].append(ring_w)
                    if feature_markers.get(ring_name, {}).get("center_norm") is None:
                        ring_idx = int(ring_name.rsplit("_", 1)[-1])
                        feature_markers[ring_name] = _feature_marker(sname, ring_idx, ring_center, ring_frac)
            for tb_name, tb_w in _measure_torso_bands(s_mask, s_lm):
                supp_measurements[tb_name].append(tb_w)

        for seg_idx, seg in enumerate(SEGMENTS):
            name = seg["name"]
            start, end = _segment_axis_points(lm, seg_idx)
            primary_w = None
            if start is not None and end is not None:
                primary_w = measure_local_width(mask, (start + end) * 0.5, end - start)
            if primary_w is None:
                if name in ("arm_left", "arm_right"):
                    primary_w = _measure_arm_width(mask, lm, seg_idx)
                else:
                    mp = get_segment_midpoint(lm, seg_idx)
                    primary_w = measure_apparent_width(mask, mp) if mp is not None else None

            all_w = []
            if primary_w is not None:
                all_w.append(primary_w)
            all_w.extend(supp_measurements[name])

            if all_w:
                final_w = float(np.median(all_w))
            else:
                final_w = None

            if final_w is not None and effective_px_per_cm != pixels_per_cm:
                final_w = final_w * (pixels_per_cm / effective_px_per_cm)

            widths_raw[name].append(final_w)
            widths_angles[name].append(float(deg))

            length = get_segment_length(lm, seg_idx, image_height=mask_pixel_height,
                                        pixels_per_cm=pixels_per_cm)
            if length is not None:
                lengths_per_seg[name].append(length)

            primary_rings = {
                ring_name: (ring_w, ring_center, ring_frac)
                for ring_name, ring_w, ring_center, ring_frac in _measure_segment_rings(mask, lm, seg_idx)
            }
            for ring_idx in range(int(RING_COUNTS.get(name, 1))):
                ring_name = _ring_key(name, ring_idx)
                all_ring_w = []
                if ring_name in primary_rings:
                    ring_w, ring_center, ring_frac = primary_rings[ring_name]
                    all_ring_w.append(ring_w)
                    feature_markers[ring_name] = _feature_marker(name, ring_idx, ring_center, ring_frac)
                all_ring_w.extend(supp_measurements[ring_name])
                if all_ring_w:
                    final_ring_w = float(np.median(all_ring_w))
                    if effective_px_per_cm != pixels_per_cm:
                        final_ring_w = final_ring_w * (pixels_per_cm / effective_px_per_cm)
                else:
                    final_ring_w = None
                widths_raw[ring_name].append(final_ring_w)
                widths_angles[ring_name].append(float(deg))

        for tb_name, tb_w in _measure_torso_bands(mask, lm):
            all_tb = [tb_w] + supp_measurements[tb_name]
            final_tb = float(np.median(all_tb))
            if effective_px_per_cm != pixels_per_cm:
                final_tb = final_tb * (pixels_per_cm / effective_px_per_cm)
            widths_raw[tb_name].append(final_tb)
            widths_angles[tb_name].append(float(deg))
        for tb_name in TORSO_BAND_NAMES:
            if tb_name not in [t[0] for t in _measure_torso_bands(mask, lm)]:
                if len(widths_raw[tb_name]) < deg + 1:
                    widths_raw[tb_name].append(None)
                    widths_angles[tb_name].append(float(deg))

    for name in all_seg_names:
        while len(widths_raw[name]) < 360:
            widths_raw[name].append(None)
            widths_angles[name].append(float(len(widths_raw[name])))

    widths_cm = {}
    for name in all_seg_names:
        w_cm = []
        for w in widths_raw[name]:
            if w is not None:
                w_cm.append(w / pixels_per_cm)
            else:
                w_cm.append(None)
        widths_cm[name] = np.array(w_cm, dtype=float)

    lengths_cm = {}
    measured_total_cm = 0.0
    for seg in SEGMENTS:
        name = seg["name"]
        ltype = seg.get("length_type", "path")
        if ltype == "ar_residual":
            lengths_cm[name] = 0.0
            continue
        if lengths_per_seg[name]:
            avg_len = np.median(lengths_per_seg[name]) / pixels_per_cm
        else:
            avg_len = 0.0
        lengths_cm[name] = avg_len
        if ltype in ("vertical", "euclidean_3d", "path") and name not in ("arm_left", "arm_right"):
            measured_total_cm += avg_len

    head_len = subject_height_cm * 0.13
    body_height = subject_height_cm - head_len
    lengths_cm["head"] = head_len
    if measured_total_cm > 0 and measured_total_cm != body_height:
        scale = body_height / measured_total_cm
        for name in list(lengths_cm.keys()):
            if name != "head":
                lengths_cm[name] *= scale

    torso_len = lengths_cm.get("torso_upper", 0.0) + lengths_cm.get("torso_lower", 0.0)
    for i in range(6):
        lengths_cm[f"torso_band_{i}"] = torso_len / 6.0 if torso_len > 0 else 3.0

    for seg in SEGMENTS:
        name = seg["name"]
        seg_len = lengths_cm.get(name, 0.0)
        count = int(RING_COUNTS.get(name, 1))
        for ring_idx in range(count):
            ring_name = _ring_key(name, ring_idx)
            lengths_cm[ring_name] = seg_len / max(count, 1) if seg_len > 0 else 1.0

    return widths_cm, lengths_cm, mask_pixel_height, feature_markers


def resolve_occlusions(widths, lengths, angles_deg):
    from scipy.ndimage import gaussian_filter1d

    all_names = list(widths.keys())

    widths_filled = {}
    for name in all_names:
        w = widths[name].copy()

        mask_valid = ~np.isnan(w)
        if np.sum(mask_valid) < 3:
            widths_filled[name] = w
            continue

        x = np.where(mask_valid)[0]
        y = w[mask_valid]
        w_interp = np.interp(
            np.arange(360),
            x,
            y,
            left=y[0] if len(y) > 0 else 0,
            right=y[-1] if len(y) > 0 else 0,
        )

        for pair in SYMMETRY_PAIRS:
            if name == pair[0]:
                other = pair[1]
                if other in widths:
                    w_other = widths[other]
                    other_mirrored = np.roll(w_other[::-1], 180)
                    still_bad = np.isnan(widths[name])
                    other_good = ~np.isnan(widths[other])
                    use_symmetry = still_bad & other_good
                    w_interp[use_symmetry] = other_mirrored[use_symmetry]

        w_smooth = gaussian_filter1d(w_interp, sigma=1.5, mode="wrap")
        widths_filled[name] = w_smooth

    return widths_filled


def _estimate_silhouette_height(primary_frames):
    heights = []
    for item in primary_frames[:30]:
        idx, bgr, mask, lm, angle = item
        if mask is None:
            continue
        rows = np.any(mask > 0, axis=1)
        if not np.any(rows):
            continue
        top = np.argmax(rows)
        bottom = len(rows) - np.argmax(rows[::-1]) - 1
        heights.append(bottom - top)
    if not heights:
        return None
    return float(np.median(heights))


def _fallback_calibration(primary_frames):
    for item in primary_frames:
        idx, bgr, mask, lm, angle = item
        if mask is not None:
            return float(mask.shape[0])
    return 480.0


def run_segment_tracking(primary_frames, supplementary_frames, subject_height_cm):
    print(f"[rotation_scan] Tracking segments across {len(primary_frames)} frames")

    widths, lengths, mask_px_height, feature_markers = track_segments_across_frames(
        primary_frames, supplementary_frames, subject_height_cm
    )

    print(f"  silhouette height: {mask_px_height:.0f}px = {subject_height_cm}cm")

    widths_filled = resolve_occlusions(widths, lengths, np.arange(360))

    for name in sorted(widths.keys()):
        valid = np.sum(~np.isnan(widths[name]))
        filled_valid = np.sum(~np.isnan(widths_filled[name]))
        print(f"  {name}: {valid}/360 valid, {filled_valid}/360 after fill")

    calibration = {
        "pixels_per_cm": mask_px_height / subject_height_cm if subject_height_cm > 0 else 1.0,
        "silhouette_height_px": float(mask_px_height),
        "mask_pixel_height": float(mask_px_height),
        "feature_markers": feature_markers,
        "feature_marker_count": len(feature_markers),
        "measurement_model": "local_bone_perpendicular_rings",
    }

    return widths, widths_filled, lengths, calibration
