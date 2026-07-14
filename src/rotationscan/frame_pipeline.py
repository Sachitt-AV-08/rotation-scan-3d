import os
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

try:
    from rembg import remove as _rembg_remove
    _HAS_REMBG = True
except ImportError:
    _HAS_REMBG = False

try:
    import mediapipe as mp
    _HAS_MEDIAPIPE = True
except ImportError:
    _HAS_MEDIAPIPE = False


_MODEL_DIR = Path(__file__).parent / "models"
_POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
_FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)

_MASK_METHODS = ("mog2", "rembg", "rembg_halfres", "fallback")


def _ensure_model(model_name, url):
    _MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = _MODEL_DIR / model_name
    if not model_path.exists():
        print(f"  downloading {model_name}...")
        urllib.request.urlretrieve(url, str(model_path))
        print(f"  saved to {model_path}")
    return str(model_path)


def extract_frames(video_path, max_frames=1200):
    cap = cv2.VideoCapture(video_path)
    frames = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx >= max_frames:
            break
        frames.append((idx, frame))
        idx += 1
    cap.release()
    return frames


def detect_masks(frames, method="mog2", batch_size=8, progress_interval=30):
    n = len(frames)
    if method == "rembg" and _HAS_REMBG:
        return _detect_masks_rembg_full(frames, batch_size, progress_interval)
    elif method == "rembg_halfres" and _HAS_REMBG:
        return _detect_masks_rembg_halfres(frames, batch_size, progress_interval)
    elif method == "mog2":
        return _detect_masks_mog2(frames, progress_interval)
    else:
        if method not in _MASK_METHODS:
            print(f"  [warning] unknown mask method '{method}', falling back")
        return _fallback_masks(frames, progress_interval)


def _detect_masks_mog2(frames, progress_interval=30):
    results = []
    n = len(frames)
    start = time.time()
    mog = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)

    for i, (idx, bgr) in enumerate(frames):
        fg_mask = mog.apply(bgr)
        _, mask = cv2.threshold(fg_mask, 127, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            cleaned = np.zeros_like(mask)
            cv2.drawContours(cleaned, [largest], -1, 255, thickness=cv2.FILLED)
            mask = cleaned

        mask = cv2.dilate(mask, kernel, iterations=1)
        results.append((idx, mask))

        if (i + 1) % progress_interval == 0:
            elapsed = time.time() - start
            rate = (i + 1) / max(elapsed, 0.01)
            remain = (n - i - 1) / max(rate, 0.01)
            print(f"    mask {i+1}/{n} ({rate:.1f} fps, ~{remain:.0f}s remaining)")
    return results


def _detect_masks_rembg_full(frames, batch_size=8, progress_interval=30):
    results = []
    n = len(frames)
    start = time.time()
    total_processed = 0
    for i in range(0, n, batch_size):
        batch = frames[i:i + batch_size]
        for idx, bgr in batch:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            try:
                out = _rembg_remove(rgb)
                gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
                _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
            except Exception:
                mask = _simple_bg_remove(bgr, bgr.shape[:2])
            results.append((idx, mask))
            total_processed += 1
            if total_processed % progress_interval == 0:
                elapsed = time.time() - start
                rate = total_processed / max(elapsed, 0.01)
                remain = (n - total_processed) / max(rate, 0.01)
                print(f"    mask {total_processed}/{n} ({rate:.2f} fps, ~{remain:.0f}s remaining)")
    return results


def _detect_masks_rembg_halfres(frames, batch_size=8, progress_interval=30):
    results = []
    n = len(frames)
    start = time.time()
    total_processed = 0
    for i in range(0, n, batch_size):
        batch = frames[i:i + batch_size]
        for idx, bgr in batch:
            h, w = bgr.shape[:2]
            small = cv2.resize(bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            try:
                out = _rembg_remove(rgb)
                gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
                _, mask_small = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
                mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
            except Exception:
                mask = _simple_bg_remove(bgr, bgr.shape[:2])
            results.append((idx, mask))
            total_processed += 1
            if total_processed % progress_interval == 0:
                elapsed = time.time() - start
                rate = total_processed / max(elapsed, 0.01)
                remain = (n - total_processed) / max(rate, 0.01)
                print(f"    mask {total_processed}/{n} ({rate:.2f} fps, ~{remain:.0f}s remaining)")
    return results


def _fallback_masks(frames, progress_interval=30):
    results = []
    n = len(frames)
    start = time.time()
    for i, (idx, bgr) in enumerate(frames):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 0, 20])
        upper = np.array([180, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)
        results.append((idx, mask))
        if (i + 1) % progress_interval == 0:
            elapsed = time.time() - start
            print(f"    mask {i+1}/{n} ({elapsed:.1f}s elapsed)")
    return results


def detect_landmarks(frames, progress_interval=30):
    if not _HAS_MEDIAPIPE:
        return [(idx, None) for idx, _ in frames]

    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    pose_model_path = _ensure_model("pose_landmarker_lite.task", _POSE_MODEL_URL)
    face_model_path = _ensure_model("face_landmarker.task", _FACE_MODEL_URL)

    results = []
    n = len(frames)
    start = time.time()

    pose_options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=pose_model_path),
        running_mode=vision.RunningMode.IMAGE,
        min_pose_detection_confidence=0.3,
        min_tracking_confidence=0.3,
        output_segmentation_masks=False,
    )
    face_options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=face_model_path),
        running_mode=vision.RunningMode.IMAGE,
        min_face_detection_confidence=0.3,
        min_tracking_confidence=0.3,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    with vision.PoseLandmarker.create_from_options(pose_options) as pose_model, \
         vision.FaceLandmarker.create_from_options(face_options) as face_model:

        for i, (idx, bgr) in enumerate(frames):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            pose_result = pose_model.detect(mp_image)
            landmarks = {}
            if pose_result.pose_landmarks:
                arr = []
                for lm in pose_result.pose_landmarks[0]:
                    arr.append([lm.x, lm.y, lm.z, lm.visibility])
                landmarks["pose"] = np.array(arr, dtype=float)
            else:
                landmarks["pose"] = None

            if pose_result.pose_world_landmarks:
                arr = []
                for lm in pose_result.pose_world_landmarks[0]:
                    arr.append([lm.x, lm.y, lm.z])
                landmarks["world_pose"] = np.array(arr, dtype=float)
            else:
                landmarks["world_pose"] = None

            face_result = face_model.detect(mp_image)
            if face_result.face_landmarks:
                arr = []
                for lm in face_result.face_landmarks[0]:
                    arr.append([lm.x, lm.y, lm.z, lm.visibility])
                landmarks["face"] = np.array(arr, dtype=float)
            else:
                landmarks["face"] = None

            results.append((idx, landmarks))

            if (i + 1) % progress_interval == 0:
                elapsed = time.time() - start
                rate = (i + 1) / max(elapsed, 0.01)
                remain = (n - i - 1) / max(rate, 0.01)
                print(f"    landmarks {i+1}/{n} ({rate:.1f} fps, ~{remain:.0f}s remaining)")
    return results


def filter_frames(frames_with_data, min_mask_ratio=0.03, min_confidence=0.3):
    filtered = []
    for item in frames_with_data:
        idx, bgr, mask, landmarks = item
        if mask is None:
            continue
        mask_ratio = np.count_nonzero(mask) / mask.size
        if mask_ratio < min_mask_ratio:
            continue
        if landmarks is None or landmarks.get("pose") is None:
            continue
        avg_conf = np.mean(landmarks["pose"][:, 3])
        if avg_conf < min_confidence:
            continue
        filtered.append(item)
    return filtered


def _simple_bg_remove(bgr, shape_hint=None):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def run_frame_pipeline(video_path, max_frames=1200, mask_method="mog2"):
    print(f"[rotation_scan] Extracting frames from {video_path}")
    raw_frames = extract_frames(video_path, max_frames=max_frames)
    print(f"  extracted {len(raw_frames)} frames")

    print(f"  detecting masks (method={mask_method})...")
    masks = detect_masks(raw_frames, method=mask_method)

    print(f"  detecting landmarks...")
    landmarks = detect_landmarks(raw_frames)

    combined = [(idx, bgr, mask, lm)
                for (idx, bgr), (_, mask), (_, lm)
                in zip(raw_frames, masks, landmarks)]

    print(f"  filtering...")
    filtered = filter_frames(combined)
    print(f"  kept {len(filtered)} of {len(raw_frames)} frames")

    return filtered
