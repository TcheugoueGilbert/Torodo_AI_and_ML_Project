"""Loom vibration: cleaning rules (field-notes.md) and features."""
import csv, hashlib, wave
from pathlib import Path
import numpy as np
import pandas as pd

COUNTS_PER_G = 4096
LABELS = ["normal", "bearing_wear", "belt_slip", "misalignment"]
BASIC = ["rms_g", "peak_g", "crest_factor"]

def fix_label(text):
    t = "".join(c for c in str(text).lower() if c.isalpha())
    if t in ("normal", "oknormal"): return "normal"
    if t in ("bearingwear", "brgwear"): return "bearing_wear"
    if t in ("beltslip", "beltslipping"): return "belt_slip"
    if t in ("misalignment", "misaligned"): return "misalignment"
    if t in ("", "nan"): return None
    raise ValueError(f"unknown label: {text!r}")

def load(path):
    """Signal in g and the sample rate read from the WAV header."""
    with wave.open(path if hasattr(path, "read") else str(path), "rb") as w:
        fs = w.getframerate()
        counts = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return counts.astype(float) / COUNTS_PER_G, fs

def saturated(x):
    c = np.round(x * COUNTS_PER_G)
    hit = (c >= 32767) | (c <= -32768)
    return bool(np.any(hit[:-2] & hit[1:-1] & hit[2:]))

def features(x, fs):
    x = x - x.mean()  # remove the sensor's constant offset
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / fs)
    total = power.sum()
    band = lambda lo, hi: float(power[(f >= lo) & (f < hi)].sum() / total)
    run = (f >= 5) & (f <= 40)
    speed = float(f[run][np.argmax(power[run])])
    at = lambda hz: float(power[np.abs(f - hz) <= 1].sum())
    env = np.abs(x)
    return dict(
        rms_g=rms, peak_g=peak, crest_factor=peak / rms,
        kurtosis=float(np.mean(x ** 4) / rms ** 4),
        running_speed_hz=speed,
        spectral_centroid_hz=float((f * power).sum() / total),
        band_0_50=band(0, 50), band_50_200=band(50, 200),
        band_200_500=band(200, 500), band_500_1000=band(500, 1000.01),
        # own: misalignment adds energy at twice running speed
        harmonic_2x_ratio=at(2 * speed) / (at(speed) + 1e-12),
        # own: impacts make the rectified signal spikier than steady vibration
        impulse_factor=float(peak / env.mean()),
    )

def build(data_dir):
    """Apply rules 1-6 in order. Returns (usable, unlabelled, log)."""
    data_dir = Path(data_dir)
    rows = list(csv.DictReader(open(data_dir / "loom_recordings_sep2026.csv", encoding="utf-8-sig")))
    listed = {r["file"] for r in rows}
    log = [(p.name, "rule 1: WAV has no log row") for p in sorted((data_dir / "wav").glob("*.wav"))
           if f"wav/{p.name}" not in listed]
    seen, usable, unlabelled = {}, [], []
    for r in sorted(rows, key=lambda r: r["recording_id"]):
        rid, path = r["recording_id"], data_dir / r["file"]
        if not path.exists():
            log.append((rid, "rule 2: WAV file missing")); continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            log.append((rid, f"rule 3: exact copy of {seen[digest]}")); continue
        seen[digest] = rid
        label = fix_label(r["technician_label"])
        x, fs = load(path)
        rec = dict(recording_id=rid, loom_id=r["loom_id"], hall=r["hall"], sample_rate_hz=fs, label=label)
        if label is None:
            log.append((rid, "rule 4: no condition typed (predicted later)"))
        if x.std() < 0.01:
            log.append((rid, "rule 5: flat signal, sensor disconnected")); continue
        if saturated(x):
            log.append((rid, "rule 6: sensor saturated")); continue
        rec.update(features(x, fs))
        (usable if label else unlabelled).append(rec)
    return pd.DataFrame(usable), pd.DataFrame(unlabelled), log
