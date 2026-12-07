import time

import cv2
import numpy as np

from config import CLASSES, DATA_DIR, SEQ_LEN
from hand_utils import detect_frame, draw_hands

# 换人录制时改成 p02、p03……
PERSON_ID = "p01"

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 30)

class_idx = 0
state = "idle"  # idle / ready / recording
state_start = 0.0
frame_buf = []
saved_count = 0
frame_index = 0

print("操作：")
print("n：切换当前类别")
print("r：准备并录制一段")
print("q：退出")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    features, result = detect_frame(rgb, frame_index)
    frame_index += 1
    draw_hands(frame, result)

    current_label = CLASSES[class_idx]

    cv2.putText(
        frame,
        f"person: {PERSON_ID}   class: {current_label}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )
    cv2.putText(
        frame,
        "n=switch class  r=record  q=quit",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    now = time.time()

    if state == "ready":
        remain = 1.0 - (now - state_start)

        if remain > 0:
            cv2.putText(
                frame,
                f"Ready {remain:.1f}",
                (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2
            )
        else:
            state = "recording"
            frame_buf = []
            saved_count = 0

    elif state == "recording":
        frame_buf.append(features)
        saved_count += 1

        cv2.putText(
            frame,
            f"REC {saved_count}/{SEQ_LEN}",
            (10, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2
        )

        if saved_count >= SEQ_LEN:
            save_dir = DATA_DIR / current_label
            save_dir.mkdir(parents=True, exist_ok=True)

            existing = list(save_dir.glob(f"{PERSON_ID}_s*.npz"))
            max_id = 0

            for path in existing:
                try:
                    max_id = max(
                        max_id,
                        int(path.stem.split("_s")[-1])
                    )
                except ValueError:
                    pass

            seg_id = f"s{max_id + 1:02d}"
            save_path = save_dir / f"{PERSON_ID}_{seg_id}.npz"

            np.savez(
                save_path,
                data=np.array(frame_buf, dtype=np.float32),
                label=current_label
            )

            print("已保存：", save_path)
            state = "idle"
            frame_buf = []
            saved_count = 0

    cv2.imshow("capture", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("n") and state == "idle":
        class_idx = (class_idx + 1) % len(CLASSES)
        print("当前类别：", CLASSES[class_idx])

    if key == ord("r") and state == "idle":
        state = "ready"
        state_start = time.time()

cap.release()
cv2.destroyAllWindows()
