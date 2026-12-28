import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from loom import features, fix_label, saturated

def test_sine():
    for fs in (2000, 4000):
        t = np.arange(2 * fs) / fs
        f = features(np.sin(2 * np.pi * 20 * t), fs)
        assert abs(f["rms_g"] - 0.7071) < 1e-3
        assert abs(f["crest_factor"] - 1.414) < 1e-2
        assert f["running_speed_hz"] == 20

def test_labels():
    assert fix_label("BRG WEAR") == "bearing_wear"
    assert fix_label("ok - normal") == "normal"
    assert fix_label("") is None

def test_saturation():
    assert saturated(np.array([0, 32767, 32767, 32767]) / 4096)
    assert not saturated(np.array([32767, 32767, 0, 32767]) / 4096)
