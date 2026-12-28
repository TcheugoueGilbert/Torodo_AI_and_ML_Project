"""Run: uvicorn api:app --app-dir src"""
import io, wave
from fastapi import FastAPI, File, HTTPException, UploadFile
from predict import predict

app = FastAPI(title="Loom fault classifier")

@app.get("/health")
def health():
    return {"status": "up"}

@app.post("/predict")
def classify(file: UploadFile = File(...)):
    data = file.file.read(1_000_000)
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getnframes() < w.getframerate():
                raise ValueError
        return predict(io.BytesIO(data))
    except (wave.Error, EOFError, ValueError):
        raise HTTPException(400, "Send a mono 16-bit WAV of at least 1 second")
