"""
The Random Forest classifier identifies network traffic belonging to four target classes: 
three known device classes and `Unknown`.

Development workflow:

1. Data preparation: Load the composed training dataset and apply the shared cleaning 
and preprocessing functions.
2. Model configuration: Construct a scikit-learn pipeline combining preprocessing with 
a Random Forest classifier. The final configuration uses `random_state=42`, `n_jobs=-1` 
and `class_weight="balanced"`.
3. Model experimentation: Evaluate candidate configurations using the validation procedure 
implemented in the model-development scripts. Record the metrics and rationale supporting 
the selected configuration.
4. Validation: Examine per-class recall, other classification metrics, confusion matrices 
and performance variability across validation folds.
5. Unknown-device assessment: Evaluate traffic from devices excluded from training to measure 
how frequently the model classifies unfamiliar-device traffic as `Unknown`.
6. Final training: Fit the selected pipeline on the complete composed training pool and 
save it as `models/rf_4class_final.pkl`.
7. Feature inspection: Print the 15 highest-ranked features according to the 
Random Forest's impurity-based feature importance scores.

Important implementation details:

- The preprocessing and classifier are saved together in one pipeline to maintain 
    consistent transformations during inference.
- Class balancing is enabled to account for differences in training-set class frequencies.
- The final training script fits the model on the complete composed training pool. 
    It does not reserve a validation split from that pool.
- The separate unseen-device dataset is used for a final sanity check. Its results should not be 
    confused with the validation metrics used to select the model.
- The final model's performance and configuration-selection rationale should be documented using 
    the experiment results from `train_supervised_v2.py`.
"""

import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix


# ============================================================
# 1. PROJECT SETUP
# ============================================================

# Locate the project's root directory.
# This allows the script to find datasets, source files, and models
# regardless of the directory from which the script is executed.

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add the src directory to Python's module search path so that
# project-specific data-cleaning functions can be imported.

sys.path.insert(0, str(PROJECT_ROOT / "src"))
from data.util_data_cleaning import clean, get_numerical_cols, get_preprocessor, get_imputer


# ============================================================
# 2. CONFIGURATION AND FILE PATHS
# ============================================================

# Fix the random seed to make the model's random operations
# reproducible when the same data and configuration are used.

RANDOM_SEED = 42
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Dataset containing the labelled traffic used to train the model.

COMPOSED_TRAIN_CSV = PROCESSED_DIR / "composed_train_pool.csv"

# Dataset containing traffic from devices excluded from training.
# This is used to check whether the model can identify unfamiliar
# device traffic as "Unknown".

UNKNOWN_HELDOUT_CSV = PROCESSED_DIR / "unknown_heldout.csv"

# Location where the final trained pipeline will be saved.

MODEL_OUT_PATH = PROJECT_ROOT / "models" / "rf_4class_final.pkl"


def main():

    # Create the models directory if it does not already exist.

    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


    # ========================================================
    # 3. LOAD AND PREPARE THE TRAINING DATA
    # ========================================================

    df = pd.read_csv(COMPOSED_TRAIN_CSV, low_memory=False)

    # Apply the project's standard cleaning procedure.
    # X contains the input features, while y contains the target
    # labels that the model must learn to predict.

    X, y = clean(df)

    # Print the dataset size and class distribution.
    # This helps identify class imbalance before training.

    print(f"Training on full composed_train_pool.csv: {len(X):,} rows, "
          f"classes: {y.value_counts().to_dict()}")


    # ========================================================
    # 4. BUILD THE PREPROCESSING AND CLASSIFICATION PIPELINE
    # ========================================================

    # Identify numerical features so that the appropriate
    # preprocessing and missing-value imputation can be applied.

    numerical_cols = get_numerical_cols(X)

    # Build the preprocessing component using the project's
    # configured imputer.

    preprocessor = get_preprocessor(get_imputer(numerical_cols))

    # Combine preprocessing and classification into one pipeline.
    #
    # Keeping these steps together ensures that new data receives
    # the same transformations as the training data during inference.

    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("clf", RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1, class_weight="balanced")),
    ])


    # ========================================================
    # 5. TRAIN THE FINAL MODEL
    # ========================================================

    # Fit the complete pipeline on the prepared training data.
    # The preprocessor learns its transformations from X, and the
    # Random Forest learns to predict the labels in y.

    pipe.fit(X, y)
    print(
        "Model fitted on the complete composed training pool. "
        "The separate Unknown held-out dataset was not used for fitting.\n"
    )


    # ========================================================
    # 6. SAVE THE TRAINED MODEL
    # ========================================================

    joblib.dump(pipe, MODEL_OUT_PATH)
    print(f"Saved to {MODEL_OUT_PATH}\n")


    # ========================================================
    # 7. TEST ON DEVICES NEVER SEEN DURING TRAINING
    # ========================================================

    # Load traffic from devices deliberately excluded from the
    # training process (unknown_heldout.csv).

    heldout_df = pd.read_csv(UNKNOWN_HELDOUT_CSV, low_memory=False)

    # Apply the same cleaning procedure used for training.
    # The labels are not needed here because this check focuses on
    # whether the model predicts "Unknown" for unfamiliar devices.

    X_heldout, _ = clean(heldout_df)

    # Predict the class of each held-out traffic record.

    y_heldout_pred = pipe.predict(X_heldout)

    # Calculate the proportion of held-out records classified
    # as Unknown.
    #
    # Because every record belongs to an unseen device, this is
    # an Unknown-detection rate for this particular dataset.

    unknown_recall = (pd.Series(y_heldout_pred) == "Unknown").mean()

    print("=== Final sanity check: devices never used in training at all ===")
    print(f"Rows: {len(heldout_df):,}")
    print(f"Unknown recall: {unknown_recall:.3f}\n")


    # ========================================================
    # 8. GENERATE A CONFUSION MATRIX FOR THE HELD-OUT CHECK
    # ========================================================

    # Every held-out record is assumed to belong to the Unknown
    # category because its device was excluded from training.

    y_heldout_true = pd.Series(["Unknown"] * len(heldout_df))

    # Compare the assumed true labels with the model's predictions.
    # The class order is taken from the trained pipeline.

    cm = confusion_matrix(y_heldout_true, y_heldout_pred, labels=pipe.classes_)
    print(f"Confusion matrix (rows=true, cols=predicted, order={list(pipe.classes_)}):")
    print(cm)

    # Only the Unknown row contains observations.
    # The other rows are zero because this dataset contains no
    # ground-truth examples of the three known device classes.

    print("(Only the Unknown row has real data -- the other rows are all-zero because")
    print("every row here truly IS Unknown; there's nothing to compare against for the")
    print("other 3 classes in this specific check.)\n")


    # ========================================================
    # 9. SUMMARISE THE HELD-OUT PREDICTIONS
    # ========================================================

    # Count how many records the model assigned to each class.

    counts = pd.Series(y_heldout_pred).value_counts()
    print("Summary:")
    for cls in pipe.classes_:

        # Retrieve the number of records predicted as this class.
        # Calculate the percentage of all held-out records.

        n = counts.get(cls, 0)
        pct = 100 * n / len(heldout_df)

        # Separate successful Unknown predictions from records
        # incorrectly assigned to one of the known device classes.

        label = "correctly flagged Unknown" if cls == "Unknown" else f"wrongly called {cls}"
        print(f"  {n:>7,} rows ({pct:5.1f}%) {label}")
    print("(For full validation results -- per-class recall, stability across folds,")
    print("the LIFX investigation -- see train_supervised_v2.py's output and your write-up.)\n")


    # ========================================================
    # 10. IDENTIFY FEATURE IMPORTANCE
    # ========================================================

    # Retrieve the feature names generated by the preprocessing step.
    # These names correspond to the transformed features used by
    # the Random Forest, not necessarily the original raw columns.

    feature_names = pipe.named_steps["preprocess"].get_feature_names_out()

    # Extract the Random Forest's impurity-based feature importances.   

    importances = pipe.named_steps["clf"].feature_importances_

    # Pair each feature name with its importance score, sort the
    # scores in descending order, and retain the top 15.
    top_features = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(15)
    print("=== Top 15 features (final model) ===")
    print(top_features.to_string())


# ============================================================
# 11. REUSABLE MODEL LOADER
# ============================================================

def load_final_model():
    """
    Load the saved preprocessing and classification pipeline.

    Other scripts can import this function to obtain the trained
    model without retraining it.

    Example:
        from train_final_model import load_final_model

        pipe = load_final_model()
        predictions = pipe.predict(X_new)
    """
    return joblib.load(MODEL_OUT_PATH)


if __name__ == "__main__":
    main()