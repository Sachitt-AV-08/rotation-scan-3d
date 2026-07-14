import numpy as np


def extract_hip_z_series(filtered_frames):
    frame_indices = []
    L_z = []
    R_z = []
    for idx, bgr, mask, lm in filtered_frames:
        pose = lm.get("pose")
        if pose is None or len(pose) < 25:
            continue
        l_z = pose[23, 2]
        r_z = pose[24, 2]
        if np.isnan(l_z) or np.isnan(r_z):
            continue
        frame_indices.append(idx)
        L_z.append(l_z)
        R_z.append(r_z)
    return np.array(frame_indices), np.array(L_z), np.array(R_z)


def extract_shoulder_z_series(filtered_frames):
    frame_indices = []
    L_z = []
    R_z = []
    for idx, bgr, mask, lm in filtered_frames:
        pose = lm.get("pose")
        if pose is None or len(pose) < 13:
            continue
        l_z = pose[11, 2]
        r_z = pose[12, 2]
        if np.isnan(l_z) or np.isnan(r_z):
            continue
        frame_indices.append(idx)
        L_z.append(l_z)
        R_z.append(r_z)
    return np.array(frame_indices), np.array(L_z), np.array(R_z)


def _fit_sine_wave(D, t):
    n = len(D)
    D_demean = D - np.mean(D)

    fft = np.fft.rfft(D_demean)
    freqs = np.fft.rfftfreq(n)
    peak_idx = np.argmax(np.abs(fft))
    if peak_idx == 0:
        peak_idx = 1
    omega = 2 * np.pi * freqs[peak_idx]

    sin_wt = np.sin(omega * t)
    cos_wt = np.cos(omega * t)
    A_mat = np.column_stack([sin_wt, cos_wt, np.ones_like(t)])
    coeffs, _, _, _ = np.linalg.lstsq(A_mat, D, rcond=None)

    C1, C2, offset = coeffs
    amplitude = np.sqrt(C1**2 + C2**2)
    phase = np.arctan2(C2, C1)

    D_fitted = C1 * sin_wt + C2 * cos_wt + offset
    fit_error = np.sqrt(np.mean((D - D_fitted)**2))

    return D_fitted, amplitude, phase, omega, fit_error


def _kalman_filter_angles(angles_deg):
    n = len(angles_deg)
    if n < 3:
        return angles_deg

    dt = 1.0
    F = np.array([[1.0, dt], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.diag([0.5, 0.1])
    R = np.diag([4.0])

    x = np.array([angles_deg[0], angles_deg[1] - angles_deg[0] if n > 1 else 0.0])
    P = np.eye(2) * 10.0

    smoothed = [angles_deg[0]]
    for i in range(1, n):
        x = F @ x
        P = F @ P @ F.T + Q

        z = angles_deg[i]
        y = z - H @ x
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y
        P = (np.eye(2) - K @ H) @ P
        smoothed.append(float(x[0]))

    return np.array(smoothed)


def assign_angles(filtered_frames):
    n = len(filtered_frames)
    t = np.arange(n, dtype=float)

    hip_idx, Lz_hip, Rz_hip = extract_hip_z_series(filtered_frames)
    sh_idx, Lz_sh, Rz_sh = extract_shoulder_z_series(filtered_frames)

    D_hip = Lz_hip - Rz_hip
    D_sh = Lz_sh - Rz_sh

    hip_fitted, amp_h, phase_h, omega_h, err_h = _fit_sine_wave(D_hip, t[:len(D_hip)])
    sh_fitted, amp_s, phase_s, omega_s, err_s = _fit_sine_wave(D_sh, t[:len(D_sh)])

    def _angles_from_signal(D_signal, t_signal, amp, phase, omega):
        if len(D_signal) < 10:
            return None, 1e6
        n_s = len(D_signal)
        phi = omega * t_signal + phase
        phi = phi - phi[0]
        ang = np.degrees(phi) % 360
        fitted = amp * np.sin(omega * t_signal + phase)
        fe = float(np.std(D_signal - fitted))
        return ang, fe

    hip_angles, hip_err = _angles_from_signal(D_hip, t[:len(D_hip)], amp_h, phase_h, omega_h)
    sh_angles, sh_err = _angles_from_signal(D_sh, t[:len(D_sh)], amp_s, phase_s, omega_s)

    if hip_angles is not None and sh_angles is not None:
        hip_w = 1.0 / max(hip_err, 0.001)
        sh_w = 1.0 / max(sh_err, 0.001)
        total_w = hip_w + sh_w

        combined = np.zeros(n)
        for i in range(n):
            hip_a = hip_angles[i] if i < len(hip_angles) else 0.0
            sh_a = sh_angles[i] if i < len(sh_angles) else 0.0
            combined[i] = (hip_w * hip_a + sh_w * sh_a) / total_w

        combined_err = (hip_err + sh_err) / 2.0
    elif hip_angles is not None:
        combined = hip_angles.copy()
        combined_err = hip_err
        hip_w, sh_w = 1.0, 0.0
    elif sh_angles is not None:
        combined = sh_angles.copy()
        combined_err = sh_err
        hip_w, sh_w = 0.0, 1.0
    else:
        combined = np.linspace(0, 360, n, endpoint=False)
        combined_err = 10.0
        hip_w, sh_w = 0.0, 0.0

    combined_smooth = _kalman_filter_angles(combined)
    combined_smooth = combined_smooth % 360

    angle_stats = {
        "hip_amplitude": float(amp_h),
        "hip_fit_error": float(err_h),
        "shoulder_amplitude": float(amp_s),
        "shoulder_fit_error": float(err_s),
        "hip_weight": float(hip_w / max(hip_w + sh_w, 0.001)),
        "shoulder_weight": float(sh_w / max(hip_w + sh_w, 0.001)),
        "combined_fit_error": float(combined_err),
        "kalman_applied": True,
    }

    return combined_smooth, angle_stats


def select_primary_frames(filtered_frames, angles):
    from collections import defaultdict

    bins = defaultdict(list)
    for (idx, bgr, mask, lm), angle in zip(filtered_frames, angles):
        deg = int(round(angle)) % 360
        bins[deg].append((idx, bgr, mask, lm, angle))

    primary = []
    supplementary = []
    coverage = {}

    for deg in range(360):
        candidates = bins.get(deg, [])
        coverage[deg] = len(candidates)
        if not candidates:
            primary.append((None, None, None, None, float(deg)))
            continue

        best = max(candidates, key=lambda x: (
            np.mean(x[3].get("pose", np.zeros((33,)))[:, 3])
            if x[3] and x[3].get("pose") is not None else 0
        ))
        primary.append(best)

        for c in candidates:
            if c is not best:
                supplementary.append(c)

    all_assigned_angles = set()
    for deg, angle in zip(np.round(angles).astype(int), angles):
        all_assigned_angles.add(int(deg))

    return primary, supplementary, coverage


def run_angle_detection(filtered_frames):
    print(f"[rotation_scan] Assigning angles to {len(filtered_frames)} frames")

    if len(filtered_frames) < 10:
        n = len(filtered_frames)
        angles = np.linspace(0, 360, n, endpoint=False)
        return _fallback_angle_assign(filtered_frames, angles)

    angles, angle_stats = assign_angles(filtered_frames)

    primary, supplementary, coverage = select_primary_frames(
        filtered_frames,
        angles
    )

    covered = sum(1 for c in coverage.values() if c > 0)
    angle_stats["total_frames"] = len(filtered_frames)
    angle_stats["degrees_covered"] = covered

    print(f"  hip_error={angle_stats['hip_fit_error']:.5f}, "
          f"shoulder_error={angle_stats['shoulder_fit_error']:.5f}, "
          f"combined_error={angle_stats['combined_fit_error']:.5f}")
    print(f"  {covered}/360 degrees have at least one frame")
    print(f"  {len(primary)} primary frames, {len(supplementary)} supplementary frames")

    return primary, supplementary, coverage, angle_stats


def _fallback_angle_assign(filtered_frames, angles):
    print(f"  [fallback] assuming uniform angular velocity")
    primary = []
    supplementary = []
    coverage = {}
    for deg in range(360):
        coverage[deg] = 0

    for (idx, bgr, mask, lm), angle in zip(filtered_frames, angles):
        deg = int(round(angle)) % 360
        if coverage[deg] == 0:
            primary.append((idx, bgr, mask, lm, angle))
            coverage[deg] = 1
        else:
            supplementary.append((idx, bgr, mask, lm, angle))
            coverage[deg] += 1

    angle_stats = {
        "amplitude": 0.0,
        "phase": 0.0,
        "fit_error": 1.0,
        "total_frames": len(filtered_frames),
        "degrees_covered": sum(1 for c in coverage.values() if c > 0),
    }
    return primary, supplementary, coverage, angle_stats
