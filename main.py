from fastapi import FastAPI
from pydantic import BaseModel
from ultralytics import YOLO
import cv2
import numpy as np
import base64
import asyncio

app = FastAPI()

# Load model
model = YOLO("best.pt")

# Giới hạn xử lý đồng thời (VD: 2 request cùng lúc)
semaphore = asyncio.Semaphore(2)

class ImageBase64(BaseModel):
    image: str  # chuỗi base64

@app.get("/")
def root():
    return {"message": "YOLOv8 API running"}

@app.post("/detect")
async def detect_image(data: ImageBase64):
    async with semaphore:
        try:
            # Decode base64 -> bytes
            image_data = base64.b64decode(data.image)

            # bytes -> numpy array
            np_img = np.frombuffer(image_data, np.uint8)

            # numpy -> OpenCV image
            img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

            if img is None:
                return {"error": "Invalid image"}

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

        except Exception as e:
            return {"error": str(e)}