from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
import cv2
import numpy as np

app = FastAPI()

# Load model
model = YOLO("best.pt")

@app.get("/")
def root():
    return {"message": "YOLOv8 API running"}

@app.post("/detect")
async def detect_image(file: UploadFile = File(...)):
    contents = await file.read()
    np_img = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    results = model(img)

    detections = []
    for box in results[0].boxes:
        detections.append({
            "class_id": int(box.cls[0]),
            "confidence": float(box.conf[0]),
            "x1": float(box.xyxy[0][0]),
            "y1": float(box.xyxy[0][1]),
            "x2": float(box.xyxy[0][2]),
            "y2": float(box.xyxy[0][3]),
        })

    return {"predictions": detections}
