"""Usage: python src/predict.py file1.wav [file2.wav ...]"""
import sys
from pathlib import Path
import joblib
import pandas as pd
from loom import load, features, saturated

MODEL = Path(__file__).resolve().parents[1] / "outputs" / "model.joblib"

def predict(path, bundle=None):
    bundle = bundle or joblib.load(MODEL)  # only load model files you trust
    x, fs = load(path)
    if x.std() < 0.01:
        return {"status": "rejected", "reason": "flat signal: check the sensor connection"}
    if saturated(x):
        return {"status": "rejected", "reason": "sensor saturated: record again"}
    X = pd.DataFrame([features(x, fs)])[bundle["features"]]
    p = bundle["model"].predict_proba(X)[0]
    i = p.argmax()
    return {"status": "ok", "label": str(bundle["model"].classes_[i]), "probability": round(float(p[i]), 3)}

if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f, predict(f))
