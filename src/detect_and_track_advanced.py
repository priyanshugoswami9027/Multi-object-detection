from ultralytics import YOLO
import cv2
import numpy as np

model = YOLO('models/yolov8n.pt')  # Load YOLOv8 nano model (fastest)

def detect_objects(frame):
    results = model.predict(source=frame, save=False, verbose=False)
    annotated_frame = results[0].plot()
    object_count = len(results[0].boxes)
    return annotated_frame, object_count
