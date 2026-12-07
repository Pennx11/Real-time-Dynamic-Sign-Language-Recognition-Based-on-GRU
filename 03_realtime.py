import json
import time
from collections import Counter, deque

import cv2
import torch

from config import (
    MODEL_PATH,
    LABEL_MAP_PATH,
    WINDOW,
    CONF_THRESHOLD,
    VOTE_SIZE,
    MAX_EMPTY_FRAMES
)
from hand_utils import detect_frame, draw_hands
from model import GRUModel

checkpoint = torch.load(MODEL_PATH, map_location="cpu")
labels = checkpoint["labels"]

with open(LABEL_MAP_PATH, "r", encoding="utf-8") as file:
    label2idx = json.load(file)

idx2label = {int(value): key for key, value in label2idx.items()}

model = GRUModel(len(labels))
model.load_state_dict(checkpoint["model_state"])
model.eval()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 30)

history = deque(maxlen=WINDOW)
votes = deque(maxlen=VOTE_SIZE)
empty_count = 0
final_text = "等待手势"
last_time = time.time()
fps = 0.0
frame_index = 0

print("实时识别已启动，按 q 退出")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    features, result = detect_frame(rgb, frame_index)
    frame_index += 1
    draw_hands(frame, result)

    has_hand = (features[63] > 0.5) or (features[127] > 0.5)

    if has_hand:
        empty_count = 0
        history.append(features)
    else:
        empty_count += 1

        if empty_count >= MAX_EMPTY_FRAMES:
            history.clear()
            votes.clear()
            final_text = "未检测到手"

    if len(history) == WINDOW:
        x = torch.tensor(
            list(history),
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.no_grad():
            output = model(x)
            probs = torch.softmax(output, dim=1)
            confidence, pred = probs.max(dim=1)

        if confidence.item() >= CONF_THRESHOLD:
            votes.append(int(pred.item()))

            if votes:
                final_id = Counter(votes).most_common(1)[0][0]
                final_text = (
                    f"{idx2label[final_id]}  "
                    f"{confidence.item():.2f}"
                )
        else:
            final_text = f"不确定  {confidence.item():.2f}"

    now = time.time()
    fps = 0.9 * fps + 0.1 * (
        1.0 / max(now - last_time, 1e-6)
    )
    last_time = now

    cv2.putText(
        frame,
        final_text,
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )
    cv2.putText(
        frame,
        f"window={len(history)}/{WINDOW}  fps={fps:.1f}",
        (10, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("realtime", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
