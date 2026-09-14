"""
What's different from train_supervised.py:
  - The original trains on 3 classes only (TP-Link Tapo Camera, Amazon Plug, LIFX Lightbulb),
    using filtered_benign_devices.csv (built from data_prep.py).
  - This version trains on 4 classes: the same 3, plus "Unknown" for traffic from
    other devices. It uses composed_train_pool.csv (built by data_prep_rf.py) instead.
 
Checks added to make sure the model is generalizing, not memorizing:
  1. Device overlap check -- confirms no device appears in both the train pool and
     the held-out set (should already be true from data_prep_rf.py, checked again here).
  2. Stability check -- leave-one-file-out across the 4 raw BenignTraffic files. Earlier
     grouping attempts (source_file, device+source_file, StratifiedGroupKFold) all failed
     because the known-class rows (from filtered_benign_devices.csv, built on a teammate's
     machine) and the Unknown rows (built locally) recorded different absolute paths for
     what are actually the same 4 underlying raw files -- so grouping by the raw path
     string treated them as entirely separate groups with zero overlap, and any split
     could wipe a whole class out of train or test. Normalizing source_file to just the
     filename fixes this: rows from the same physical file now group together correctly,
     however they were generated.
  3. Standard test -- same as before, held-out rows from the training dataset.
  4. Feature importance -- prints what the model is actually relying on, as a sanity
     check that nothing identity-like slipped through cleaning.
  5. Generalization test -- devices the model has NEVER seen labeled as Unknown.
  6. Per-device breakdown -- shows which specific held-out devices get misclassified,
     so it's clear whether errors are spread out or concentrated on a few devices.
 
Known limitation -- LIFX Lightbulb recall:
  The stability check below shows LIFX recall swings from 0.43 to 0.98 depending on
  which file is held out, while the other 3 classes stay consistently high. This was
  investigated in full (see lifx_investigation.py) and traced to genuine session-to-
  session behavioral variability in LIFX's traffic, made visible because LIFX has the
  least data of any class (767 rows, a single physical unit) to average over that
  variability. It was NOT caused by data leakage (device overlap check passes), class
  imbalance (class_weight='balanced' made no meaningful difference), or a data-prep bug.
  The final model (train_final_model.py) trains on all 4 files combined, so it isn't
  forced to generalize to a session mode it's never seen, the way these CV folds
  artificially are -- though this can't be fully verified without a 5th LIFX capture.
"""

import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from data_cleaning import clean, get_numerical_cols, get_preprocessor, get_imputer

RANDOM_SEED = 42
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
COMPOSED_TRAIN_CSV = PROCESSED_DIR / "composed_train_pool.csv"
UNKNOWN_HELDOUT_CSV = PROCESSED_DIR / "unknown_heldout.csv"
MODEL_OUT_PATH = PROJECT_ROOT / "models" / "rf_4class_final.pkl"


def main():
    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(COMPOSED_TRAIN_CSV, low_memory=False)
    X, y = clean(df)
    print(f"Training on full composed_train_pool.csv: {len(X):,} rows, "
          f"classes: {y.value_counts().to_dict()}")

    numerical_cols = get_numerical_cols(X)
    preprocessor = get_preprocessor(get_imputer(numerical_cols))
    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("clf", RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1, class_weight="balanced")),
    ])
    pipe.fit(X, y)
    print("Model fitted on all 4 files -- nothing held out.\n")

    joblib.dump(pipe, MODEL_OUT_PATH)
    print(f"Saved to {MODEL_OUT_PATH}\n")

    # final documented sanity check -- these 21 devices were never used anywhere in
    # training, at any point, so this is a genuinely honest (if informal) final check
    heldout_df = pd.read_csv(UNKNOWN_HELDOUT_CSV, low_memory=False)
    X_heldout, _ = clean(heldout_df)
    y_heldout_pred = pipe.predict(X_heldout)
    unknown_recall = (pd.Series(y_heldout_pred) == "Unknown").mean()

    print("=== Final sanity check: devices never used in training at all ===")
    print(f"Rows: {len(heldout_df):,}")
    print(f"Unknown recall: {unknown_recall:.3f}\n")

    # confusion matrix -- every row here is truly "Unknown" by construction, so only
    # the Unknown row is populated; the other 3 rows are all-zero, which is expected,
    # not a bug (there's no real Amazon Plug/LIFX/TP-Link traffic in this held-out set)
    y_heldout_true = pd.Series(["Unknown"] * len(heldout_df))
    cm = confusion_matrix(y_heldout_true, y_heldout_pred, labels=pipe.classes_)
    print(f"Confusion matrix (rows=true, cols=predicted, order={list(pipe.classes_)}):")
    print(cm)
    print("(Only the Unknown row has real data -- the other rows are all-zero because")
    print("every row here truly IS Unknown; there's nothing to compare against for the")
    print("other 3 classes in this specific check.)\n")

    # plain-language summary -- easier to read than the matrix alone
    counts = pd.Series(y_heldout_pred).value_counts()
    print("Summary:")
    for cls in pipe.classes_:
        n = counts.get(cls, 0)
        pct = 100 * n / len(heldout_df)
        label = "correctly flagged Unknown" if cls == "Unknown" else f"wrongly called {cls}"
        print(f"  {n:>7,} rows ({pct:5.1f}%) {label}")
    print("(For full validation results -- per-class recall, stability across folds,")
    print("the LIFX investigation -- see train_supervised_v2.py's output and your write-up.)\n")

    feature_names = pipe.named_steps["preprocess"].get_feature_names_out()
    importances = pipe.named_steps["clf"].feature_importances_
    top_features = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(15)
    print("=== Top 15 features (final model) ===")
    print(top_features.to_string())


def load_final_model():
    """Convenience loader for other scripts that just need predictions, e.g.:
        from train_final_model import load_final_model
        pipe = load_final_model()
        pipe.predict(X_new)
    """
    return joblib.load(MODEL_OUT_PATH)


if __name__ == "__main__":
    main()