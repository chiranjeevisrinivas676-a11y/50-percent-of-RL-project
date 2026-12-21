"""Train the threat detection + classification model (Random Forest).

The detector is the ML half of the system: it says WHAT the traffic probably
is. The RL agent (env/ + agents/) decides WHAT TO DO about it.

Outputs:
  models/detector.joblib         trained pipeline
  data/test_pool.npz             held-out flows with detector probabilities,
                                 used by the RL environment so the agent sees
                                 realistic detection mistakes
  results/detector_report.txt    precision / recall / F1 per class
  results/confusion_matrix.png
"""
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (CLASSES, DATA_DIR, FEATURES, MODELS_DIR, PROCESSED,  # noqa: E402
                    RESULTS_DIR, SEED)


def build_model():
    return make_pipeline(
        FunctionTransformer(np.log1p),          # flow features are heavy-tailed
        StandardScaler(),
        RandomForestClassifier(n_estimators=150, max_depth=18, n_jobs=-1,
                               class_weight="balanced_subsample",
                               random_state=SEED),
    )


def main():
    df = pd.read_csv(PROCESSED)
    X = df[FEATURES].to_numpy(dtype=np.float64)
    y = df["Label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3,
                                              stratify=y, random_state=SEED)
    model = build_model().fit(X_tr, y_tr)

    proba = model.predict_proba(X_te)
    pred = proba.argmax(1)
    report = classification_report(y_te, pred, target_names=CLASSES, digits=3)
    print(report)

    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODELS_DIR / "detector.joblib")
    (RESULTS_DIR / "detector_report.txt").write_text(report)

    np.savez_compressed(DATA_DIR / "test_pool.npz", X=X_te.astype(np.float32),
                        y=y_te, proba=proba.astype(np.float32))

    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_te, pred, display_labels=CLASSES, normalize="true",
        values_format=".2f", cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("Threat classifier - normalized confusion matrix")
    plt.xticks(rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=130)
    print("Saved detector, test pool, report and confusion matrix.")


if __name__ == "__main__":
    main()
