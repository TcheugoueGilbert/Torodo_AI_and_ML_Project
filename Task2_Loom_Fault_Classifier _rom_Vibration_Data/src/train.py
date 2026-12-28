"""Run: python src/train.py  -> features, metrics, figures, predictions, model."""
import json
from pathlib import Path
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, ConfusionMatrixDisplay, recall_score
from sklearn.model_selection import train_test_split, StratifiedKFold, GroupKFold, cross_val_predict
from loom import build, BASIC, LABELS, load

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "outputs", ROOT / "figures"

def forest():
    return RandomForestClassifier(n_estimators=300, random_state=42)

def plot_cm(y, p, title, name):
    cm = confusion_matrix(y, p, labels=LABELS)
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(cmap="Blues", xticks_rotation=30, colorbar=False)
    plt.title(title); plt.tight_layout(); plt.savefig(FIG / name, dpi=150); plt.close()
    return cm.tolist()

def main():
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    df, unl, log = build(ROOT / "data")
    df.to_csv(OUT / "features.csv", index=False)
    (ROOT / "cleaning_log.md").write_text(
        "# Cleaning log\n\n| Recording | Reason |\n|---|---|\n" + "".join(f"| {a} | {b} |\n" for a, b in log)
        + "\nFixes: label spellings mapped to four names; sample rate read from each WAV header; signal mean removed.\n")
    res = {"usable": len(df), "unlabelled": len(unl), "counts": df.label.value_counts().to_dict()}
    y = df.label
    cols = [c for c in df.columns if c not in ("recording_id", "loom_id", "hall", "sample_rate_hz", "label")]
    for tag, feats in (("basic3", BASIC), ("full", cols)):
        X = df[feats]
        tr, te = train_test_split(df.index, test_size=0.2, random_state=42, stratify=y)
        p = forest().fit(X.loc[tr], y[tr]).predict(X.loc[te])
        r = {"n_test": len(te), "acc_80_20": accuracy_score(y[te], p), "f1_80_20": f1_score(y[te], p, average="macro")}
        r["cm_80_20"] = plot_cm(y[te], p, f"{tag}: 80/20 test", f"cm_{tag}_holdout.png")
        for name, cv, g in (("A_shuffled", StratifiedKFold(5, shuffle=True, random_state=42), None),
                            ("B_new_looms", GroupKFold(4), df.loom_id)):
            for model, mn in ((forest(), name), (DummyClassifier(), "baseline_" + name)):
                f1 = []
                for a, b in cv.split(X, y, g):
                    model.fit(X.iloc[a], y.iloc[a])
                    f1.append(f1_score(y.iloc[b], model.predict(X.iloc[b]), labels=LABELS, average="macro", zero_division=0))
                r[mn] = [float(np.mean(f1)), float(np.std(f1))]
            pred = cross_val_predict(forest(), X, y, cv=cv, groups=g)
            r[name + "_acc"] = accuracy_score(y, pred)
            r[name + "_recall"] = dict(zip(LABELS, recall_score(y, pred, labels=LABELS, average=None)))
            r[name + "_cm"] = plot_cm(y, pred, f"{tag}: {name}", f"cm_{tag}_{name}.png")
        res[tag] = r
    model = forest().fit(df[cols], y)
    joblib.dump({"model": model, "features": cols}, OUT / "model.joblib")
    imp = pd.Series(model.feature_importances_, cols).sort_values()
    res["importance"] = imp[::-1].round(3).to_dict()
    imp.plot.barh(title="Feature importance"); plt.tight_layout(); plt.savefig(FIG / "importance.png", dpi=150); plt.close()
    pr = model.predict_proba(unl[cols])
    unl.assign(predicted_label=model.classes_[pr.argmax(1)], probability=pr.max(1).round(3))[
        ["recording_id", "predicted_label", "probability"]].to_csv(OUT / "uninspected_predictions.csv", index=False)
    df.label.value_counts()[LABELS].plot.bar(title="Usable recordings per condition", rot=20); plt.tight_layout(); plt.savefig(FIG / "counts.png", dpi=150); plt.close()
    fig, ax = plt.subplots(4, 2, figsize=(10, 9))
    for i, lab in enumerate(LABELS):
        rid = df[df.label == lab].recording_id.iloc[0]
        x, fs = load(ROOT / "data" / "wav" / (rid.lower().replace("-", "_") + ".wav")); x = x - x.mean()
        ax[i, 0].plot(np.arange(len(x)) / fs, x, lw=.5); ax[i, 0].set_title(f"{lab} ({rid})")
        ax[i, 1].plot(np.fft.rfftfreq(len(x), 1 / fs), np.abs(np.fft.rfft(x * np.hanning(len(x)))), lw=.5); ax[i, 1].set_xlim(0, 500)
    ax[3, 0].set_xlabel("time (s)"); ax[3, 1].set_xlabel("frequency (Hz)"); plt.tight_layout(); plt.savefig(FIG / "signals.png", dpi=130); plt.close()
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res)); print((OUT / "uninspected_predictions.csv").read_text())
    print(df.groupby("label")[cols].median().T.round(3).to_string()); print(df.groupby(["hall", "label"]).running_speed_hz.median())

if __name__ == "__main__":
    main()
