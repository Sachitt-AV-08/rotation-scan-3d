# Rotation-Scan: per-degree anatomical cross-sectional body reconstruction
# from a single uncalibrated monocular video.

SEGMENTS = [
    dict(id=0, name="head",
         landmarks=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
         length_type="ar_residual",
         parent="neck"),

    dict(id=1, name="neck",
         landmarks=[7, 8, 9, 10],
         length_type="vertical",
         length_top=[7, 8], length_bot=[11, 12],
         parent="torso_upper"),

    dict(id=2, name="torso_upper",
         landmarks=[11, 12, 23, 24],
         length_type="vertical",
         length_top=[11, 12], length_bot=[23, 24],
         parent="torso_lower"),

    dict(id=3, name="torso_lower",
         landmarks=[23, 24],
         length_type="vertical",
         length_top=[23, 24], length_bot=[25, 26],
         parent="hips"),

    dict(id=4, name="arm_left",
         landmarks=[11, 13, 15],
         length_type="euclidean_3d",
         length_top=[11], length_bot=[15],
         parent="shoulder_l"),
    dict(id=5, name="arm_right",
         landmarks=[12, 14, 16],
         length_type="euclidean_3d",
         length_top=[12], length_bot=[16],
         parent="shoulder_r"),

    dict(id=6, name="thigh_left",
         landmarks=[23, 25],
         length_type="euclidean_3d",
         length_top=[23], length_bot=[25],
         parent="hip_l"),
    dict(id=7, name="shin_left",
         landmarks=[25, 27],
         length_type="euclidean_3d",
         length_top=[25], length_bot=[27],
         parent="knee_l"),
    dict(id=8, name="thigh_right",
         landmarks=[24, 26],
         length_type="euclidean_3d",
         length_top=[24], length_bot=[26],
         parent="hip_r"),
    dict(id=9, name="shin_right",
         landmarks=[26, 28],
         length_type="euclidean_3d",
         length_top=[26], length_bot=[28],
         parent="knee_r"),

    dict(id=10, name="foot_left",
         landmarks=[27, 29, 31],
         length_type="euclidean_3d",
         length_top=[27], length_bot=[31],
         parent="ankle_l"),
    dict(id=11, name="foot_right",
         landmarks=[28, 30, 32],
         length_type="euclidean_3d",
         length_top=[28], length_bot=[32],
         parent="ankle_r"),
]

SEGMENT_NAMES = [s["name"] for s in SEGMENTS]
NUM_SEGMENTS = len(SEGMENTS)

HIERARCHY = {
    "head":        "neck",
    "neck":        "torso_upper",
    "torso_upper": "torso_lower",
    "torso_lower": "hips",
    "arm_left":    "torso_upper",
    "arm_right":   "torso_upper",
    "thigh_left":  "torso_lower",
    "thigh_right": "torso_lower",
    "shin_left":   "thigh_left",
    "shin_right":  "thigh_right",
    "foot_left":   "shin_left",
    "foot_right":  "shin_right",
}

SYMMETRY_PAIRS = [
    ("arm_left", "arm_right"),
    ("thigh_left", "thigh_right"),
    ("shin_left", "shin_right"),
    ("foot_left", "foot_right"),
]

RING_COUNTS = {
    "head": 3,
    "neck": 3,
    "torso_upper": 8,
    "torso_lower": 8,
    "arm_left": 5,
    "arm_right": 5,
    "thigh_left": 7,
    "thigh_right": 7,
    "shin_left": 5,
    "shin_right": 5,
    "foot_left": 4,
    "foot_right": 4,
}

FEATURE_LABELS = {
    "head": ["chin", "mid_face", "crown"],
    "neck": ["lower_neck", "mid_neck", "upper_neck"],
    "torso_upper": [
        "upper_chest", "chest", "lower_chest", "ribcage",
        "upper_waist", "mid_waist", "lower_waist", "solar_plexus",
    ],
    "torso_lower": [
        "navel", "abdomen", "lower_abdomen", "upper_hip",
        "hip", "glute_upper", "glute_mid", "crotch_transition",
    ],
    "arm_left": ["left_deltoid", "left_upper_arm", "left_biceps", "left_forearm", "left_wrist"],
    "arm_right": ["right_deltoid", "right_upper_arm", "right_biceps", "right_forearm", "right_wrist"],
    "thigh_left": ["left_hip", "left_upper_thigh", "left_mid_thigh", "left_lower_thigh", "left_knee_upper", "left_knee", "left_knee_lower"],
    "thigh_right": ["right_hip", "right_upper_thigh", "right_mid_thigh", "right_lower_thigh", "right_knee_upper", "right_knee", "right_knee_lower"],
    "shin_left": ["left_upper_calf", "left_calf", "left_lower_calf", "left_ankle_upper", "left_ankle"],
    "shin_right": ["right_upper_calf", "right_calf", "right_lower_calf", "right_ankle_upper", "right_ankle"],
    "foot_left": ["left_heel", "left_midfoot", "left_ball", "left_toe"],
    "foot_right": ["right_heel", "right_midfoot", "right_ball", "right_toe"],
}

__all__ = [
    "SEGMENTS", "SEGMENT_NAMES", "NUM_SEGMENTS",
    "HIERARCHY", "SYMMETRY_PAIRS", "RING_COUNTS", "FEATURE_LABELS",
    # Pipeline API
    "run_rotation_scan",
    "rotation_scan_available",
    "RotationScanWrapper",
]

from .pipeline_adapter import run_rotation_scan, rotation_scan_available, RotationScanWrapper
