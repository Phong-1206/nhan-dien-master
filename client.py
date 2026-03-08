import requests
import base64
import time
import asyncio
import httpx
import sys


url = "http://103.137.184.228:8000/detect"
#url = "http://127.0.0.1:8000/detect"
start = time.perf_counter()
with open("test.png", "rb") as f:
    img_bytes = f.read()

img_base64 = base64.b64encode(img_bytes).decode("utf-8")
end = time.perf_counter()

total_time = end - start
print(f"Total time: {total_time:.4f} seconds")
payload = {
    "image": img_base64
}


while True: 
    try:
        print(f"-------------------------------")
        start = time.perf_counter()
        response = requests.post(url, json=payload)
        end = time.perf_counter()

        total_time = end - start
        print(f"Total time: {total_time:.4f} seconds")
        print(response.json())
        break
    except KeyboardInterrupt:
        print("Admin: Dừng")
        sys.exit(0)