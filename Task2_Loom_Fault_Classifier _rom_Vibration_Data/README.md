# Task 2: Loom Fault Classifier from Vibration Data

Classifies a 2-second loom vibration recording as `normal`, `bearing_wear`, `belt_slip` or `misalignment`.

> All data is synthetic (Tantuvi Textiles is fictional). Do not use this model for safety decisions on real machines.

## Results (201 usable recordings, 24 looms)

| Model | Accuracy, 80/20 | Macro-F1, shuffled 5-fold | Macro-F1, new looms (GroupKFold) |
|---|---|---|---|
| Baseline (always normal) | 61% | 0.191 | 0.190 |
| 3 numbers (RMS, peak, crest) | 78% | 0.594 ± 0.061 | 0.453 ± 0.013 |
| 12 features | 98% | 0.953 ± 0.017 | **0.917 ± 0.057** |

Believe the last column: the mill will use the model on looms it has not heard. Shuffled folds let the same loom appear in training and test, so they look better.

![Confusion matrix, new looms](figures/cm_full_B_new_looms.png)

- **Confused:** with 3 numbers, bearing wear is called normal. With 12 features the main error is belt slip called normal (4 of 21).
- **Top features:** running speed (belt slip slows it), 500-1000 Hz energy and spectral centroid (bearing bursts are high-pitched). Twice-running-speed energy points to misalignment.
- **Next idea:** measure beat-to-beat speed variation to catch mild belt slip.
- **Limitation:** one month, one loom model, simulated signals.

## Quick start

```bash
pip install -r requirements.txt
python src/train.py          # features, metrics, figures, model, predictions
python src/dashboard.py      # outputs/dashboard.html
python -m pytest -q tests
python src/predict.py data/wav/lv_0008.wav
uvicorn api:app --app-dir src   # http://localhost:8000/docs
```

Docker: `docker build -t loom . && docker run -p 127.0.0.1:8000:8000 loom`

## Layout

| Path | Content |
|---|---|
| `notebooks/` | Executed Colab notebook (the six steps) |
| `src/` | Cleaning, features, training, prediction, API, dashboard |
| `data/` | Log sheet, field notes, WAV files |
| `outputs/` | `features.csv`, metrics, predictions, model, dashboard |
| `cleaning_log.md` | Every dropped or unlabelled recording and why |
| `docs/` | Technical report, user guide, article, LinkedIn post |
