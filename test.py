from ultralytics import YOLO
import cv2
import json
import uuid, time

model = YOLO("best.pt")  # model của bạn
img_path = "test.png"    # ảnh local

def nhan_dien_master(img_path):
    results = model(img_path)[0]  # lấy result đầu tiên
    #img = cv2.imread(img_path)

    predictions = []

    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]

        # chuyển sang format (x,y,width,height) kiểu Roboflow
        x_center = (x1 + x2) / 2
        y_center = (y1 + y2) / 2
        width = x2 - x1
        height = y2 - y1

        predictions.append({
            "x": round(x_center, 3),
            "y": round(y_center, 3),
            "width": round(width, 3),
            "height": round(height, 3),
            "confidence": round(conf, 3),
            "class": cls_name,
            "class_id": cls_id,
            "detection_id": str(uuid.uuid4())
        })

    output = {
        "predictions": predictions
    }
    #print(output)
    print(json.dumps(output, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    while True:
        nhan_dien_master(img_path)
        time.sleep(2)