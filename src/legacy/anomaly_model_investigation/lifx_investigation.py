"""
lifx_investigation.py

Full investigation into why LIFX Lightbulb recall swings from 0.43 to 0.98 depending
on which raw file is held out in train_supervised_v2.py's leave-one-file-out check,
while the other 3 classes stay consistently high.

Runs four tests in sequence, each ruling out one possible explanation:
  1. Class weight       -- is this just class imbalance? (LIFX has far fewer rows
                            than Unknown). Compares recall with/without class_weight.
  2. Distribution shift -- do LIFX's own features actually differ between the files
                            where it's classified well vs. poorly?
  3. Error confidence   -- when the model gets LIFX wrong, is it uncertain (consistent
                            with too little data) or confidently wrong (consistent with
                            LIFX genuinely resembling something else in that file)?
  4. Session confound   -- does the SAME shift from test 2 show up for the other 3
                            classes too (a session-wide capture artifact, fixable), or
                            is it specific to LIFX (a genuine behavior difference)?

Conclusion:
 - class_weight doesn't help (rules out imbalance), 
 - LIFX's features do differ significantly between file-groups (rules out "just needs more of the same data"), 
 - the model is confidently wrong rather than uncertain (consistent with a real pattern difference,
not insufficient data)
 - the shift is NOT uniform across other classes: 
 each class shifts on its own set of features across sessions, 
 and LIFX is simply the one with too little data (767 rows) to absorb
 that normal variability.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from data.util_data_cleaning import clean, get_numerical_cols, get_preprocessor, get_imputer

RANDOM_SEED = 42
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
COMPOSED_TRAIN_CSV = PROCESSED_DIR / "composed_train_pool.csv"

GOOD_FILES = {"BenignTraffic2.csv", "BenignTraffic3.csv"}   # LIFX recall ~0.98 in these folds
BAD_FILES = {"BenignTraffic.csv", "BenignTraffic1.csv"}     # LIFX recall ~0.43 in these folds

TOP_IMPORTANCE_FEATURES = [
    "most_freq_spot", "q1", "q1_e", "med_p", "l3_ip_dst_count", "average_p",
    "min_et", "q1_p", "min_e", "max_p", "src_ip_mac_60_count", "var_p",
    "var_e", "sum_p", "src_ip_60_mean",
]
CLASSES_TO_CHECK = ["LIFX Lightbulb", "Amazon Plug", "TP-Link Tapo Camera", "Unknown"]


def build_pipeline(seed, numerical_cols, use_class_weight):
    preprocessor = get_preprocessor(get_imputer(numerical_cols))
    return Pipeline([
        ("preprocess", preprocessor),
        ("clf", RandomForestClassifier(
            random_state=seed, n_jobs=-1,
            class_weight="balanced" if use_class_weight else None,
        )),
    ])


def load_data():
    df = pd.read_csv(COMPOSED_TRAIN_CSV, low_memory=False)
    df["source_file"] = df["source_file"].apply(lambda p: Path(p).name)
    return df


def test_1_class_weight(df):
    print("=== Test 1: does class_weight fix it? (rules out class imbalance) ===")
    groups = df["source_file"]
    X, y = clean(df)
    gkf = GroupKFold(n_splits=groups.nunique())

    for use_weight in (False, True):
        recalls = []
        for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups)):
            pipe = build_pipeline(fold_idx, get_numerical_cols(X.iloc[tr_idx]), use_weight)
            pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            report = classification_report(
                y.iloc[te_idx], pipe.predict(X.iloc[te_idx]), output_dict=True, zero_division=0)
            if "LIFX Lightbulb" in report:
                recalls.append(report["LIFX Lightbulb"]["recall"])
        label = "class_weight='balanced'" if use_weight else "no class_weight"
        print(f"  {label}: LIFX recall per fold = {[round(r, 3) for r in recalls]}")
    print("If recall doesn't meaningfully change with class_weight on, imbalance isn't the cause.\n")


def test_2_distribution_shift(df):
    print("=== Test 2: do LIFX's features actually differ between good and bad files? ===")
    lifx_mask = df["device_mac"] == "LIFX Lightbulb"
    group = df["source_file"].map(lambda f: "good" if f in GOOD_FILES else ("bad" if f in BAD_FILES else "other"))

    X, _ = clean(df)  # clean the full dataset -- cleaning a single-device subset can
    X_lifx = X.loc[lifx_mask]  # hit a data_cleaning.py bug (see eda_lifx_file_comparison.py)
    group_lifx = group.loc[lifx_mask]
    numerical_cols = get_numerical_cols(X_lifx)

    good_mask = (group_lifx == "good").values
    bad_mask = (group_lifx == "bad").values

    results = []
    for col in numerical_cols:
        good_vals, bad_vals = X_lifx.loc[good_mask, col].dropna(), X_lifx.loc[bad_mask, col].dropna()
        if len(good_vals) < 5 or len(bad_vals) < 5:
            continue
        try:
            _, p_value = mannwhitneyu(good_vals, bad_vals)
        except ValueError:
            continue
        results.append({"feature": col, "good_median": good_vals.median(),
                         "bad_median": bad_vals.median(), "p_value": p_value,
                         "is_top_importance": col in TOP_IMPORTANCE_FEATURES})

    results_df = pd.DataFrame(results).sort_values("p_value")
    n_significant = (results_df["p_value"] < 0.01).sum()
    print(f"  {n_significant} of {len(results_df)} features differ significantly (p<0.01)")
    print("  Most significant top-importance features:")
    print(results_df[results_df["is_top_importance"]].head(5).to_string(index=False))
    print("Many significant differences -> distribution shift, not just low volume.\n")
    return results_df


def test_3_error_confidence(df):
    print("=== Test 3: is the model uncertain or confidently wrong on LIFX errors? ===")
    groups = df["source_file"]
    X, y = clean(df)
    gkf = GroupKFold(n_splits=groups.nunique())

    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups)):
        held_out_file = groups.iloc[te_idx].unique()[0]
        pipe = build_pipeline(fold_idx, get_numerical_cols(X.iloc[tr_idx]), use_class_weight=False)
        pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])

        lifx_mask = (y.iloc[te_idx] == "LIFX Lightbulb").values
        if lifx_mask.sum() == 0:
            continue
        y_pred = pipe.predict(X.iloc[te_idx][lifx_mask])
        max_proba = pipe.predict_proba(X.iloc[te_idx][lifx_mask]).max(axis=1)
        wrong = y_pred != "LIFX Lightbulb"
        if wrong.any():
            print(f"  held out {held_out_file}: {wrong.sum()}/{lifx_mask.sum()} misclassified, "
                  f"mean confidence when wrong = {max_proba[wrong].mean():.3f}")
    print("Low confidence (~0.3-0.5, near a toss-up) -> consistent with too little data.")
    print("High confidence (>0.6) -> model believes a real pattern, not uncertainty.\n")


def test_4_session_confound(df):
    print("=== Test 4: does the SAME shift show up for other classes too? ===")
    group = df["source_file"].map(lambda f: "good" if f in GOOD_FILES else ("bad" if f in BAD_FILES else "other"))
    X, _ = clean(df)
    numerical_cols = [c for c in get_numerical_cols(X) if c in TOP_IMPORTANCE_FEATURES]

    rows = []
    for cls in CLASSES_TO_CHECK:
        cls_mask = (df["device_mac"] == cls).values
        good_mask = cls_mask & (group == "good").values
        bad_mask = cls_mask & (group == "bad").values
        for col in numerical_cols:
            good_vals, bad_vals = X.loc[good_mask, col].dropna(), X.loc[bad_mask, col].dropna()
            if len(good_vals) < 5 or len(bad_vals) < 5:
                continue
            good_med, bad_med = good_vals.median(), bad_vals.median()
            ratio = bad_med / good_med if good_med != 0 else float("nan")
            rows.append({"class": cls, "feature": col, "bad_over_good_ratio": ratio})

    pivot = pd.DataFrame(rows).pivot(index="feature", columns="class", values="bad_over_good_ratio")
    print(pivot.to_string())
    print("\nIf a feature's ratio is similar across ALL classes -> session-wide confound.")
    print("If each class shifts on its OWN features, with LIFX's shift not mirrored by the")
    print("others -> device-specific behavior difference, worst for LIFX due to low data volume.\n")


def main():
    df = load_data()
    test_1_class_weight(df)
    test_2_distribution_shift(df)
    test_3_error_confidence(df)
    test_4_session_confound(df)

    print("=== Conclusion ===")
    print("LIFX Lightbulb's recall instability is NOT caused by:")
    print("  - class imbalance (class_weight made no meaningful difference)")
    print("  - data leakage (ruled out separately in train_supervised_v2.py)")
    print("  - a data-prep artifact (the shift isn't uniform across all classes)")
    print("It IS explained by: genuine session-to-session behavioral variability in LIFX's")
    print("traffic, made visible because LIFX has the least data of any class (767 rows,")
    print("one physical unit) to average over that normal variability. Other classes show")
    print("similar session-to-session shifts on their own features but are more robust")
    print("to it simply by having more data (e.g. TP-Link's 6,026 rows).")


if __name__ == "__main__":
    main()