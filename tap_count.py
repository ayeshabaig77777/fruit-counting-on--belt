import cv2, sys

# ================= SETTINGS =================
VIDEO     = sys.argv[1] if len(sys.argv) > 1 else "belt.mp4"
LINE_Y    = 0.35
DISPLAY_H = 650
DELAY     = 150
# ============================================

cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    sys.exit("Video Opening Error: " + VIDEO)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30
print(f"Video: {VIDEO} | {total_frames} frames | {total_frames / fps:.1f} sec")

count, paused, frame, step, delay = 0, False, None, False, DELAY
while True:
    if frame is None or (not paused) or step:
        ok, frame = cap.read()
        if not ok:
            break
        step = False

    sc = DISPLAY_H / frame.shape[0]
    show = cv2.resize(frame, None, fx=sc, fy=sc)
    y = int(show.shape[0] * LINE_Y)
    cv2.line(show, (0, y), (show.shape[1], y), (0, 0, 255), 2)
    cv2.putText(show, f"Count: {count}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
    cv2.putText(show, "SPACE +1 | B -1 | P pause | N next frame", (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(show, "[ slower | ] faster | Q quit | delay=%dms%s" % (delay, "  PAUSED" if paused else ""),
                (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imshow("Manual count", show)

    k = cv2.waitKey(30 if paused else delay) & 0xFF
    if k == ord(" "):
        count += 1
    elif k == ord("b"):
        count = max(0, count - 1)
    elif k == ord("p"):
        paused = not paused
    elif k == ord("n"):
        step = True
        paused = True
    elif k == ord("["):
        delay = min(delay + 30, 600)
    elif k == ord("]"):
        delay = max(delay - 30, 1)
    elif k == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Manual count:", count)