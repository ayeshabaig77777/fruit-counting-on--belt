import cv2, os

VIDEOS = ["input.mp4", "input2.mp4"]
EVERY = 3               

os.makedirs("apple_frames", exist_ok=True)
n = 0
for v in VIDEOS:
    cap = cv2.VideoCapture(v)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % EVERY == 0:
            cv2.imwrite(f"apple_frames/{os.path.splitext(v)[0]}_{i}.jpg", f)
            n += 1
        i += 1
print("Frames:", n)