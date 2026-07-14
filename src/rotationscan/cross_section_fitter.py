import numpy as np

try:
    import trimesh
    _HAS_TRIMESH = True
except ImportError:
    _HAS_TRIMESH = False

from . import SEGMENTS, RING_COUNTS


def generate_ring_perimeter(a, b, theta0_deg, n=2.0, num_samples=32):
    if a < 0.1 or b < 0.1:
        return None
    phi = np.linspace(0, 2 * np.pi, num_samples, endpoint=False)
    cos_p = np.cos(phi)
    sin_p = np.sin(phi)
    x_local = b * np.sign(cos_p) * np.abs(cos_p) ** (2.0 / n)
    z_local = a * np.sign(sin_p) * np.abs(sin_p) ** (2.0 / n)
    theta0 = np.radians(float(theta0_deg))
    ct = np.cos(theta0)
    st = np.sin(theta0)
    verts = np.column_stack([
        x_local * ct - z_local * st,
        np.zeros(num_samples),
        x_local * st + z_local * ct,
    ])
    return verts


def _interpolate_ring_params(ring_list, segment_length):
    filled = []
    known = [r for r in ring_list if r.get("success")]
    if not known:
        return ring_list

    for r in ring_list:
        if r.get("success"):
            filled.append(r)
        else:
            frac = r.get("frac", 0.5)
            weights = []
            vals_a = []
            vals_b = []
            vals_t = []
            for k in known:
                w = max(1e-6, 1.0 / (abs(k["frac"] - frac) + 0.01))
                weights.append(w)
                vals_a.append(k["a"])
                vals_b.append(k["b"])
                vals_t.append(k["theta0"])
            weights = np.array(weights)
            wsum = weights.sum()
            a_int = float(np.average(vals_a, weights=weights))
            b_int = float(np.average(vals_b, weights=weights))
            t_int = float(np.average(vals_t, weights=weights))
            filled.append({
                "frac": frac,
                "a": a_int,
                "b": b_int,
                "theta0": t_int,
                "success": True,
                "interpolated": True,
            })
    return filled


def loft_ring_stack(ring_params, segment_position, segment_length,
                    num_samples=32, default_n=2.0):
    if not _HAS_TRIMESH:
        return None

    filled = _interpolate_ring_params(ring_params, segment_length)
    if not filled:
        return None

    y_start = segment_position[1] - segment_length / 2.0
    all_verts = []
    ring_offsets = []
    vert_count = 0

    for r in filled:
        frac = r["frac"]
        n = float(r.get("superellipse_n_estimate", default_n))
        verts_local = generate_ring_perimeter(
            r["a"], r["b"], r.get("theta0", 0.0),
            n=n, num_samples=num_samples,
        )
        if verts_local is None:
            continue

        y_pos = y_start + frac * segment_length
        verts_world = verts_local.copy()
        verts_world[:, 1] = y_pos
        verts_world[:, 0] += segment_position[0]
        verts_world[:, 2] += segment_position[2]

        ring_offsets.append(vert_count)
        vert_count += verts_world.shape[0]
        all_verts.append(verts_world)

    if len(all_verts) < 2:
        return None

    all_verts = np.vstack(all_verts)
    faces = []

    n_rings = len(ring_offsets)
    for ri in range(n_rings - 1):
        base0 = ring_offsets[ri]
        base1 = ring_offsets[ri + 1]
        for i in range(num_samples):
            i_next = (i + 1) % num_samples
            f0 = [base0 + i, base1 + i, base0 + i_next]
            f1 = [base1 + i, base1 + i_next, base0 + i_next]
            faces.append(f0)
            faces.append(f1)

    for ri in (0, n_rings - 1):
        base = ring_offsets[ri]
        ring_verts = all_verts[base:base + num_samples]
        centroid = ring_verts.mean(axis=0)
        centroid_idx = len(all_verts)
        all_verts = np.vstack([all_verts, centroid.reshape(1, 3)])
        for i in range(num_samples):
            i_next = (i + 1) % num_samples
            if ri == 0:
                faces.append([base + i, centroid_idx, base + i_next])
            else:
                faces.append([base + i, base + i_next, centroid_idx])

    mesh = trimesh.Trimesh(vertices=all_verts, faces=np.array(faces))
    try:
        mesh.fix_normals(True)
    except Exception:
        pass
    if mesh.vertices.shape[0] < 4 or mesh.faces.shape[0] < 4:
        return None
    return mesh


def fit_superellipse_n(widths, angles_deg, a, b, theta0_deg):
    mask = ~np.isnan(widths) & (widths > 0)
    if np.sum(mask) < 10 or a < 0.1 or b < 0.1:
        return 2.0
    w = widths[mask]
    theta = np.radians(angles_deg[mask])
    t0 = np.radians(float(theta0_deg))
    ct = np.cos(theta - t0)
    st = np.sin(theta - t0)

    best_n = 2.0
    best_err = np.inf
    for n in np.linspace(1.6, 4.8, 33):
        ct_n = np.abs(ct / a) ** n
        st_n = np.abs(st / b) ** n
        predicted = 2.0 * (ct_n + st_n) ** (-1.0 / n)
        err = float(np.nanmedian(np.abs(w - predicted)))
        if err < best_err:
            best_err = err
            best_n = n

    return round(best_n, 4)


def extract_ring_params_from_fits(ellipse_params, lengths_cm):
    ring_params = {}
    for seg in SEGMENTS:
        name = seg["name"]
        L = lengths_cm.get(name, 10.0)
        if L < 0.5:
            continue
        count = int(RING_COUNTS.get(name, 1))
        rings = []
        for ring_idx in range(count):
            ring_name = f"{name}_ring_{ring_idx:02d}"
            frac = (ring_idx + 0.5) / count
            rp = ellipse_params.get(ring_name, {})
            a_val = float(rp.get("a", 0))
            b_val = float(rp.get("b", 0))
            success = rp.get("success", False) and a_val > 0.3 and b_val > 0.3
            n_val = float(rp.get("superellipse_n_estimate", 2.0))
            rings.append({
                "frac": frac,
                "a": a_val,
                "b": b_val,
                "theta0": float(rp.get("theta0", 0.0)),
                "success": success,
                "superellipse_n_estimate": n_val,
                "residual": float(rp.get("residual", 1e6)),
            })

        if not any(r["success"] for r in rings):
            seg_rp = ellipse_params.get(name, {})
            a_val = float(seg_rp.get("a", 0))
            b_val = float(seg_rp.get("b", 0))
            if seg_rp.get("success") and a_val > 0.3 and b_val > 0.3:
                n_val = float(seg_rp.get("superellipse_n_estimate", 2.0))
                for r in rings:
                    r["a"] = a_val
                    r["b"] = b_val
                    r["success"] = True
                    r["superellipse_n_estimate"] = n_val
                    r["fallback"] = f"from segment-level fit of {name}"

        ring_params[name] = rings
    return ring_params
