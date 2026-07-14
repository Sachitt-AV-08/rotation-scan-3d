import numpy as np

try:
    import trimesh
    _HAS_TRIMESH = True
except ImportError:
    _HAS_TRIMESH = False

from . import SEGMENTS, RING_COUNTS
from .cross_section_fitter import (
    extract_ring_params_from_fits,
    loft_ring_stack,
)


def _compute_y_stack(lengths_cm, ar_height_cm=None):
    def _avg_len(a, b):
        la = lengths_cm.get(a, 0) or 0
        lb = lengths_cm.get(b, 0) or 0
        return (la + lb) / 2.0 if (la + lb) > 0 else max(la, lb)

    fh = _avg_len("foot_left", "foot_right")
    sh = _avg_len("shin_left", "shin_right")
    th = _avg_len("thigh_left", "thigh_right")
    tl = lengths_cm.get("torso_lower", 0) or 0
    tu = lengths_cm.get("torso_upper", 0) or 0
    nk = lengths_cm.get("neck", 0) or 0
    hd = lengths_cm.get("head", 0) or 0

    total = fh + sh + th + tl + tu + nk + hd
    if total < 1:
        return {}, {}

    scale = 1.0
    if ar_height_cm and ar_height_cm > 10:
        scale = ar_height_cm / total
        fh *= scale; sh *= scale; th *= scale
        tl *= scale; tu *= scale; nk *= scale; hd *= scale
        total = ar_height_cm

    scaled = {}
    scaled["foot_left"] = lengths_cm.get("foot_left", 0) * scale
    scaled["foot_right"] = lengths_cm.get("foot_right", 0) * scale
    scaled["shin_left"] = lengths_cm.get("shin_left", 0) * scale
    scaled["shin_right"] = lengths_cm.get("shin_right", 0) * scale
    scaled["thigh_left"] = lengths_cm.get("thigh_left", 0) * scale
    scaled["thigh_right"] = lengths_cm.get("thigh_right", 0) * scale
    scaled["torso_lower"] = lengths_cm.get("torso_lower", 0) * scale
    scaled["torso_upper"] = lengths_cm.get("torso_upper", 0) * scale
    scaled["neck"] = lengths_cm.get("neck", 0) * scale
    scaled["head"] = lengths_cm.get("head", 0) * scale
    scaled["arm_left"] = lengths_cm.get("arm_left", 0) * scale
    scaled["arm_right"] = lengths_cm.get("arm_right", 0) * scale

    y = -total / 2.0
    pos = {}
    pos["foot_left"] = pos["foot_right"] = y + fh / 2.0
    y += fh
    pos["shin_left"] = pos["shin_right"] = y + sh / 2.0
    y += sh
    pos["thigh_left"] = pos["thigh_right"] = y + th / 2.0
    y += th
    pos["torso_lower"] = y + tl / 2.0
    y += tl
    pos["torso_upper"] = y + tu / 2.0
    pos["arm_left"] = pos["arm_right"] = y + tu / 2.0
    y += tu
    pos["neck"] = y + nk / 2.0
    y += nk
    pos["head"] = y + hd / 2.0
    return pos, scaled


def _estimate_joint_positions(primary_frames, calibration, lengths_cm):
    pixels_per_cm = calibration.get("pixels_per_cm", 1.0)
    mask_pixel_height = calibration.get("mask_pixel_height", 0)
    if pixels_per_cm < 0.1:
        pixels_per_cm = 1.0

    ar_height_cm = mask_pixel_height / pixels_per_cm if pixels_per_cm > 0 else 175.0
    y_stack, scaled_lengths = _compute_y_stack(lengths_cm, ar_height_cm=ar_height_cm)

    image_width = 1080
    for item in primary_frames:
        _, bgr, _, _, _ = item
        if bgr is not None:
            image_width = bgr.shape[1]
            break

    subject_width_cm = image_width / pixels_per_cm if pixels_per_cm > 0 else 105.0

    landmark_positions_xz = {i: [] for i in range(33)}
    landmark_positions_z = {i: [] for i in range(33)}

    for item in primary_frames:
        _, _, _, lm, _ = item
        if lm is None or lm.get("pose") is None:
            continue
        pose = lm["pose"]
        for i in range(min(33, len(pose))):
            if pose[i, 3] > 0.3:
                landmark_positions_xz[i].append(pose[i, 0])
                landmark_positions_z[i].append(pose[i, 2])

    avg_xz = {}
    for i in range(33):
        xs = landmark_positions_xz[i]
        zs = landmark_positions_z[i]
        if len(xs) >= 3:
            avg_xz[i] = (
                (np.median(xs) - 0.5) * subject_width_cm,
                np.median(zs) * subject_width_cm,
            )
        else:
            avg_xz[i] = (0.0, 0.0)

    joint_positions = {}
    y_neck = y_stack.get("neck", 0)
    y_torso = y_stack.get("torso_upper", 0)
    joint_positions["head_top"] = np.array([avg_xz[0][0], y_stack.get("head", 0) + lengths_cm.get("head", 20) / 2.0, avg_xz[0][1]])
    joint_positions["neck"] = np.array([(avg_xz[7][0] + avg_xz[8][0] + avg_xz[11][0] + avg_xz[12][0]) / 4.0, y_neck, (avg_xz[7][1] + avg_xz[8][1] + avg_xz[11][1] + avg_xz[12][1]) / 4.0])
    joint_positions["shoulder_l"] = np.array([avg_xz[11][0], y_neck, avg_xz[11][1]])
    joint_positions["shoulder_r"] = np.array([avg_xz[12][0], y_neck, avg_xz[12][1]])
    joint_positions["torso_mid"] = np.array([(avg_xz[11][0] + avg_xz[12][0] + avg_xz[23][0] + avg_xz[24][0]) / 4.0, y_torso, (avg_xz[11][1] + avg_xz[12][1] + avg_xz[23][1] + avg_xz[24][1]) / 4.0])
    joint_positions["hip_l"] = np.array([avg_xz[23][0], y_stack.get("torso_lower", 0), avg_xz[23][1]])
    joint_positions["hip_r"] = np.array([avg_xz[24][0], y_stack.get("torso_lower", 0), avg_xz[24][1]])
    joint_positions["knee_l"] = np.array([avg_xz[25][0], (y_stack.get("thigh_left", 0) + y_stack.get("shin_left", 0)) / 2.0, avg_xz[25][1]])
    joint_positions["knee_r"] = np.array([avg_xz[26][0], (y_stack.get("thigh_right", 0) + y_stack.get("shin_right", 0)) / 2.0, avg_xz[26][1]])
    joint_positions["ankle_l"] = np.array([avg_xz[27][0], (y_stack.get("shin_left", 0) + y_stack.get("foot_left", 0)) / 2.0, avg_xz[27][1]])
    joint_positions["ankle_r"] = np.array([avg_xz[28][0], (y_stack.get("shin_right", 0) + y_stack.get("foot_right", 0)) / 2.0, avg_xz[28][1]])
    joint_positions["foot_l"] = np.array([avg_xz[29][0], y_stack.get("foot_left", 0), avg_xz[29][1]])
    joint_positions["foot_r"] = np.array([avg_xz[30][0], y_stack.get("foot_right", 0), avg_xz[30][1]])

    segment_positions = {}
    for seg in SEGMENTS:
        name = seg["name"]
        indices = seg.get("landmarks", [])
        valid = [i for i in indices if i in avg_xz]
        if valid:
            x_cm = float(np.median([avg_xz[i][0] for i in valid]))
            z_cm = float(np.median([avg_xz[i][1] for i in valid]))
        else:
            x_cm, z_cm = 0.0, 0.0
        y_cm = y_stack.get(name, 0.0)
        segment_positions[name] = np.array([x_cm, y_cm, z_cm])

    return joint_positions, segment_positions, scaled_lengths


def _make_ring_primitives(ring_params_by_seg, segment_positions, scaled_lengths):
    primitives = []
    for seg in SEGMENTS:
        name = seg["name"]
        pos = segment_positions.get(name, np.zeros(3))
        L = scaled_lengths.get(name, 10.0)
        if L < 1.0:
            continue
        rings = ring_params_by_seg.get(name, [])
        if not rings:
            continue
        y_start = pos[1] - L / 2.0
        for r in rings:
            if not r.get("success", False):
                continue
            frac = r.get("frac", 0.5)
            n_rings = len(rings)
            ry = L / max(n_rings, 1) * 0.5
            primitives.append({
                "pos": np.array([pos[0], y_start + frac * L, pos[2]]),
                "a": float(r.get("a", 5.0)),
                "b": float(r.get("b", 8.0)),
                "ry": ry,
                "superellipse_n_estimate": float(r.get("superellipse_n_estimate", 2.0)),
            })
    return primitives


def _sdf_merge_primitives(primitives, grid_res=96):
    if not primitives:
        return None

    all_pts = []
    for p in primitives:
        cx, cy, cz = p["pos"]
        rx, ry, rz = p["b"], p["ry"], p["a"]
        margin = max(rx, ry, rz) * 1.1
        all_pts.append([cx - margin, cy - margin, cz - margin])
        all_pts.append([cx + margin, cy + margin, cz + margin])
    all_pts = np.array(all_pts)
    bbox_min = all_pts.min(axis=0)
    bbox_max = all_pts.max(axis=0)
    bbox_size = bbox_max - bbox_min
    longest = bbox_size.max()
    if longest < 1:
        return None

    dims = np.maximum(
        np.round(bbox_size / longest * grid_res).astype(int), 16
    )
    xs = np.linspace(bbox_min[0], bbox_max[0], dims[0])
    ys = np.linspace(bbox_min[1], bbox_max[1], dims[1])
    zs = np.linspace(bbox_min[2], bbox_max[2], dims[2])
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    grid_shape = (len(xs), len(ys), len(zs))
    N = len(xs) * len(ys) * len(zs)

    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    sdf = -np.ones(N, dtype=np.float32)

    for p in primitives:
        cx, cy, cz = p["pos"]
        rx, ry, rz = p["b"], p["ry"], p["a"]
        if rx < 0.1 or ry < 0.1 or rz < 0.1:
            continue
        exp = float(np.clip(p.get("superellipse_n_estimate", 2.0), 1.8, 6.0))
        dx = np.abs(pts[:, 0] - cx) / rx
        dy = np.abs(pts[:, 1] - cy) / ry
        dz = np.abs(pts[:, 2] - cz) / rz
        val = 1.0 - (dx**exp + dy**exp + dz**exp)
        np.maximum(sdf, val, out=sdf)

    sdf_grid = sdf.reshape(grid_shape)

    try:
        import skimage.measure as skim
        spacing = [bbox_size[i] / max(dims[i] - 1, 1) for i in range(3)]
        verts, faces, _, _ = skim.marching_cubes(
            sdf_grid, level=0.0, spacing=spacing
        )
        verts += bbox_min
        mesh = trimesh.Trimesh(vertices=verts, faces=faces)
        try:
            mesh.fix_normals(True)
        except Exception:
            pass
        return mesh
    except Exception:
        return None


def _constrained_smooth(mesh, ring_anchor_verts, iterations=10, lamb=0.5):
    verts = mesh.vertices.copy()
    faces = mesh.faces
    adj = {i: set() for i in range(len(verts))}
    for f in faces:
        for i in range(3):
            a, b = int(f[i]), int(f[(i + 1) % 3])
            adj[a].add(b)
            adj[b].add(a)

    anchors = set(ring_anchor_verts)
    for _ in range(iterations):
        new_verts = verts.copy()
        for i in range(len(verts)):
            if i in anchors:
                continue
            neighbors = list(adj.get(i, []))
            if neighbors:
                avg = np.mean(verts[neighbors], axis=0)
                new_verts[i] = verts[i] + lamb * (avg - verts[i])
        verts = new_verts

    mesh.vertices = verts
    return mesh


def _segment_tube_mesh(name, ring_params, segment_positions, scaled_lengths):
    pos = segment_positions.get(name, np.zeros(3))
    L = scaled_lengths.get(name, 10.0)
    if L < 1.0:
        return None, None

    rings = ring_params.get(name, [])
    if not rings:
        return None, None

    tube = loft_ring_stack(
        rings,
        segment_position=pos,
        segment_length=L,
        num_samples=24,
        default_n=2.0,
    )
    if tube is None or len(tube.vertices) < 4:
        return None, None

    num_rings = len(rings)
    num_samples = 24
    expected_perimeter = num_rings * num_samples
    nv = len(tube.vertices)
    if nv >= expected_perimeter:
        anchors = list(range(expected_perimeter))
    else:
        anchors = []
    return tube, anchors


def run_body_assembly(ellipse_params, lengths_cm, primary_frames, calibration, weight_kg=None):
    print(f"[rotation_scan] Assembling body mesh (ring primitives + SDF fusion)...")

    if not _HAS_TRIMESH:
        msg = "[rotation_scan] trimesh not installed — cannot assemble mesh"
        print(msg)
        return None, msg

    joint_positions, segment_positions, scaled_lengths = _estimate_joint_positions(
        primary_frames, calibration, lengths_cm
    )

    ring_params = extract_ring_params_from_fits(ellipse_params, lengths_cm)

    ring_totals = {}
    for seg in SEGMENTS:
        name = seg["name"]
        rings = ring_params.get(name, [])
        fitted = sum(1 for r in rings if r.get("success", False))
        total = len(rings)
        ring_totals[name] = f"{fitted}/{total}"
        if fitted > 0:
            print(f"  rings {name}: {fitted}/{total} fitted")
        else:
            print(f"  rings {name}: {fitted}/{total} — using segment-level fallback")

    primitives = _make_ring_primitives(ring_params, segment_positions, scaled_lengths)
    if len(primitives) < 10:
        msg = f"[rotation_scan] Only {len(primitives)} ring primitives — aborting"
        print(msg)
        return None, msg

    print(f"[rotation_scan] SDF-fusing {len(primitives)} ring primitives...")
    mesh = _sdf_merge_primitives(primitives, grid_res=96)
    if mesh is None:
        msg = "[rotation_scan] SDF merge failed"
        print(msg)
        return None, msg

    print(f"  fused mesh: {len(mesh.vertices)}v/{len(mesh.faces)}f")

    if weight_kg is not None and weight_kg > 0:
        raw_vol_l = abs(mesh.volume) / 1000.0
        target_vol_l = weight_kg / 1.04
        s_xz = (target_vol_l / raw_vol_l) ** 0.5
        if abs(1 - s_xz) > 0.005:
            mesh.vertices[:, 0] *= s_xz
            mesh.vertices[:, 2] *= s_xz
            print(f"  volume scaling: {raw_vol_l:.1f}L -> {target_vol_l:.1f}L (XZ by {s_xz:.4f})")

    try:
        components = mesh.split(only_watertight=False)
        if len(components) > 1:
            sizes = [len(c.faces) for c in components]
            main_idx = int(np.argmax(sizes))
            kept = [c for i, c in enumerate(components) if i == main_idx or sizes[i] > sizes[main_idx] * 0.05]
            if len(kept) < len(components):
                mesh = trimesh.util.concatenate(kept)
                print(f"  removed {len(components) - len(kept)} tiny components")
    except Exception:
        pass

    volume_l = abs(mesh.volume) / 1000.0
    height_cm = mesh.vertices[:, 1].max() - mesh.vertices[:, 1].min()
    width_cm = mesh.vertices[:, 0].max() - mesh.vertices[:, 0].min()
    depth_cm = mesh.vertices[:, 2].max() - mesh.vertices[:, 2].min()

    lines = [
        "[rotation_scan] Assembly complete:",
        f"  method: ring primitives + SDF fusion",
        f"  ring primitives: {len(primitives)}",
        f"  vertices: {len(mesh.vertices)}",
        f"  faces: {len(mesh.faces)}",
        f"  volume: {volume_l:.2f} L",
        f"  height: {height_cm:.1f} cm",
        f"  width:  {width_cm:.1f} cm",
        f"  depth:  {depth_cm:.1f} cm",
    ]
    assembly_report = "\n".join(lines)
    print(assembly_report)

    return mesh, assembly_report
