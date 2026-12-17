"""
Apple Counter - YOLOv8 + ByteTrack + diagonal counting line + side dashboard.
Works with a model that has 2 classes: "Apple" (healthy) and "Damaged Apple".
Run:  python apple_counter.py
Keys: q = quit
"""
import os
import sys
import time
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------- SETTINGS (change these) ----------------
MODEL = "best.pt"
VIDEO = "input.mp4"          # 0 = webcam, or a video file name
# You can also run:  python apple_counter.py myvideo.mp4
if len(sys.argv) > 1:
    VIDEO = int(sys.argv[1]) if sys.argv[1].isdigit() else sys.argv[1]
TRACKER = "mytrack.yaml"     # your tracker file (or "bytetrack.yaml")
IMGSZ = 960
CONF = 0.4
SAVE_OUTPUT = True           # saves output_apple.mp4

# REAL_SPEED = True : video plays at its original speed. If the laptop is slow,
#   some video frames are skipped (up to MAX_SKIP in a row) to keep up.
# REAL_SPEED = False: every frame is processed (slow video, but most accurate
#   counting). Use False when you measure the counting error for the report.
REAL_SPEED = False
MAX_SKIP = 2

# Counting line, as fractions of the video frame: (x1, y1) -> (x2, y2)
# Horizontal line at 35% of the frame height (same as tap_count.py). Change these so the line sits where
# apples are already separated (not in the heap).
LINE = ((0.0, 0.35), (1.0, 0.35))

VIEW_W = 900                 # video width on screen (panel is added on the right)
PANEL_W = 260
TRAIL_LEN = 25
# ---------------------------------------------------------

GREEN = (80, 200, 80)
RED = (60, 60, 230)
WHITE = (255, 255, 255)
PANEL_BG = (30, 24, 20)


def is_damaged(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in ("damag", "rotten", "bad", "defect", "bruise"))


def side_of_line(p, a, b):
    """Which side of line a->b the point p is on (positive / negative)."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def draw_panel(h, total, healthy, damaged, in_view, fps):
    panel = np.full((h, PANEL_W, 3), PANEL_BG, dtype=np.uint8)
    f = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(panel, "APPLE COUNTER", (14, 32), f, 0.6, GREEN, 2)
    cv2.putText(panel, str(total), (14, 105), f, 2.2, WHITE, 4)
    cv2.putText(panel, "TOTAL COUNTED", (14, 132), f, 0.45, (170, 170, 170), 1)

    cv2.putText(panel, "APPLES BY CLASS", (14, 175), f, 0.45, (170, 170, 170), 1)
    cv2.rectangle(panel, (14, 188), (26, 200), GREEN, -1)
    cv2.putText(panel, "Apple", (34, 200), f, 0.55, WHITE, 1)
    cv2.putText(panel, str(healthy), (190, 200), f, 0.6, GREEN, 2)
    cv2.rectangle(panel, (14, 216), (26, 228), RED, -1)
    cv2.putText(panel, "Damaged Apple", (34, 228), f, 0.55, WHITE, 1)
    cv2.putText(panel, str(damaged), (190, 228), f, 0.6, RED, 2)

    hp = (healthy / total * 100) if total else 0.0
    dp = (damaged / total * 100) if total else 0.0
    cv2.putText(panel, "QUALITY", (14, 275), f, 0.45, (170, 170, 170), 1)
    cv2.putText(panel, "Healthy", (14, 302), f, 0.55, WHITE, 1)
    cv2.putText(panel, f"{healthy} ({hp:.0f}%)", (130, 302), f, 0.55, GREEN, 2)
    cv2.putText(panel, "Damaged", (14, 328), f, 0.55, WHITE, 1)
    cv2.putText(panel, f"{damaged} ({dp:.0f}%)", (130, 328), f, 0.55, RED, 2)

    # quality bar
    bx1, bx2, by1, by2 = 14, PANEL_W - 14, 345, 355
    cv2.rectangle(panel, (bx1, by1), (bx2, by2), (70, 70, 70), -1)
    if total:
        mid = int(bx1 + (bx2 - bx1) * healthy / total)
        cv2.rectangle(panel, (bx1, by1), (mid, by2), GREEN, -1)
        cv2.rectangle(panel, (mid, by1), (bx2, by2), RED, -1)

    cv2.putText(panel, f"In view: {in_view}", (14, h - 18), f, 0.5, WHITE, 1)
    cv2.putText(panel, f"{fps:.1f} FPS", (PANEL_W - 95, h - 18), f, 0.5, WHITE, 1)
    return panel


def main():
    model = YOLO(MODEL)
    print("Model classes:", model.names)
    if isinstance(VIDEO, str) and not os.path.exists(VIDEO):
        print(f"ERROR: video file not found: {VIDEO}")
        print("Files here:", [f for f in os.listdir(".") if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))])
        return
    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        print("ERROR: could not open video:", VIDEO)
        return

    prev_side = {}        # track id -> last side of the line
    counted = set()       # ids already counted
    counts = {}           # class name -> count
    trails = {}           # track id -> deque of centre points
    writer = None
    fps, last = 0.0, time.time()
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if isinstance(VIDEO, int):      # webcam: never skip frames
        src_fps = 0
    frame_idx, t0 = 0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        scale = VIEW_W / frame.shape[1]
        frame = cv2.resize(frame, (VIEW_W, int(frame.shape[0] * scale)))
        H, W = frame.shape[:2]
        a = (int(LINE[0][0] * W), int(LINE[0][1] * H))
        b = (int(LINE[1][0] * W), int(LINE[1][1] * H))

        res = model.track(frame, persist=True, tracker=TRACKER, imgsz=IMGSZ,
                          conf=CONF, verbose=False)[0]
        in_view = 0

        if res.boxes.id is not None:
            ids = res.boxes.id.int().tolist()
            for box, tid, c in zip(res.boxes.xyxy.tolist(), ids, res.boxes.cls.int().tolist()):
                x1, y1, x2, y2 = map(int, box)
                name = model.names[c]
                color = RED if is_damaged(name) else GREEN
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                in_view += 1

                # trail
                tr = trails.setdefault(tid, deque(maxlen=TRAIL_LEN))
                tr.append((cx, cy))
                for i in range(1, len(tr)):
                    cv2.line(frame, tr[i - 1], tr[i], color, 2)

                # box + label
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"#{tid} {name}", (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

                # line crossing
                s = side_of_line((cx, cy), a, b)
                if tid in prev_side and tid not in counted and prev_side[tid] * s < 0:
                    counted.add(tid)
                    counts[name] = counts.get(name, 0) + 1
                prev_side[tid] = s

        cv2.line(frame, a, b, (0, 220, 0), 2)

        damaged = sum(v for k, v in counts.items() if is_damaged(k))
        total = sum(counts.values())
        healthy = total - damaged

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if fps else 1.0 / max(now - last, 1e-6)
        last = now

        out = np.hstack([frame, draw_panel(H, total, healthy, damaged, in_view, fps)])
        if SAVE_OUTPUT and writer is None:
            writer = cv2.VideoWriter("output_apple.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                     src_fps or 25, (out.shape[1], out.shape[0]))

        # skip frames if we are behind the original video speed
        skipped = 0
        if REAL_SPEED and src_fps:
            behind = int((time.time() - t0) * src_fps) - frame_idx
            for _ in range(min(max(behind, 0), MAX_SKIP)):
                if not cap.grab():
                    break
                skipped += 1
            frame_idx += skipped
        if writer:
            for _ in range(1 + skipped):   # keep saved video at real duration
                writer.write(out)

        cv2.imshow("Apple Counter", out)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("FINAL COUNT:", counts, "Total:", sum(counts.values()))


if __name__ == "__main__":
    main()