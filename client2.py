import httpx
import asyncio
import base64

async def nhan_dien_qc(payload):
    url = "http://103.137.184.228:8000/detect"
    response = httpx.post(url, json=payload)
    return response.json()
    
if __name__ == "__main__":
    with open("test.png", "rb") as f:
        img_bytes = f.read()

    img_base64 = base64.b64encode(img_bytes).decode("utf-8")
    payload = {"image": img_base64}
    abc = asyncio.run(nhan_dien_qc(payload))
    print(abc)

