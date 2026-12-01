import os
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, HTTPException, Request
from PIL import Image
from PIL.Image import open as open_image
from starlette.concurrency import run_in_threadpool

from app.src.inference import analyze_image

MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(5 * 1024 * 1024)))


@asynccontextmanager
async def lifespan(_):
    await run_in_threadpool(analyze_image, Image.new("RGB", (640, 640)))
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


def analyze_jpeg(data: bytearray):
    try:
        if not data.endswith(b"\xff\xd9"):
            raise ValueError("JPEG incompleto")
        # Keep Pillow's decoder because Ultralytics patches Image.open to try HEIF.
        with open_image(BytesIO(data), formats=["JPEG"]) as image:
            image.load()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Imagem JPEG inválida") from exc
    return analyze_image(image)


@app.post("/analyze")
async def analyze(request: Request):
    if request.headers.get("content-type", "").split(";")[0] != "image/jpeg":
        raise HTTPException(415, "Envie bytes JPEG com Content-Type: image/jpeg")

    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Imagem excede o limite configurado")

    return await run_in_threadpool(analyze_jpeg, data)
