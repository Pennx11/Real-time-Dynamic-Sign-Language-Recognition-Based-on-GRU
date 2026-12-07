from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"找不到模型：{MODEL_PATH}")

with open(MODEL_PATH, "rb") as f:
    model_bytes = f.read()

base_options = python.BaseOptions(model_asset_buffer=model_bytes)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def normalize_hand(hand_landmark_list):
    # 先把 landmark 对象转成 [x,y,z] 列表
    pts_list = []
    for lm in hand_landmark_list:
        pts_list.append([lm.x, lm.y, lm.z])
    pts = np.asarray(pts_list, dtype=np.float32)

    wrist = pts[0].copy()
    pts -= wrist

    scale = np.linalg.norm(pts[9])
    if scale < 1e-6:
        scale = 1.0

    return (pts / scale).reshape(-1)


def detect_frame(rgb_image, frame_index):
    rgb_image = np.ascontiguousarray(rgb_image)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    timestamp_ms = frame_index * 33
    result = detector.detect_for_video(mp_image, timestamp_ms)

    left_data = np.zeros(63, dtype=np.float32)
    right_data = np.zeros(63, dtype=np.float32)
    left_flag = 0.0
    right_flag = 0.0

    if result.hand_landmarks:
        for hand_points, handedness in zip(result.hand_landmarks, result.handedness):
            label = handedness[0].category_name
            data = normalize_hand(hand_points)
            if label == "Left":
                left_data = data
                left_flag = 1.0
            else:
                right_data = data
                right_flag = 1.0

    features = np.concatenate([left_data, [left_flag], right_data, [right_flag]]).astype(np.float32)
    return features, result


def draw_hands(frame, result):
    if not result or not result.hand_landmarks:
        return frame
    height, width = frame.shape[:2]
    for hand_points in result.hand_landmarks:
        points = [(int(lm.x * width), int(lm.y * height)) for lm in hand_points]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
        for x, y in points:
            cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)
    return frame
