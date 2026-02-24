import requests
import base64

url = "http://127.0.0.1:8000/detect"

with open("test.png", "rb") as f:
    img_bytes = f.read()

img_base64 = base64.b64encode(img_bytes).decode("utf-8")

payload = {
    "image": img_base64
}

response = requests.post(url, json=payload)
print(response.json())