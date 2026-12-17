# Apple Counting on a Conveyor Belt (YOLOv8 + ByteTrack)

Real-time apple counting and healthy/damaged classification for the
Artificial Neural Networks course project (Jinnah University for Women).

Run: pip install ultralytics opencv-python
     python apple_counter.py your_video.mp4

Files: apple_counter.py (main program), mytrack.yaml (tracker settings),
best.pt (trained weights: Apple, Damaged Apple), tap_count.py (manual counting),
frames_apple.py (frame extraction).

Test video: https://www.shutterstock.com/video/clip-3442939069-apples-on-automatic-sorting-conveyor-belt-packing
Dataset: Roboflow project "Apple detection" (private).
Results: test mAP@50 0.872, F1 0.851, counting error 3.3% on input.mp4.
