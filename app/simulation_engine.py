"""
Simulation engine for the IoT Device Fingerprinting & Authentication System.

Place this file beside the Streamlit page files (for example, inside app/).
The loader checks both this directory and its parent for data/ and models/.

Expected project paths:
    data/simulation dataset/simulation_timeline.csv
    models/rf_4class_final.pkl
    models/isolation_forest_camera.pkl
    models/isolation_forest_lightbulb.pkl
    models/isolation_forest_plug.pkl

This module performs inference only; it does not retrain any models or write to
PostgreSQL. Ground-truth columns are retained for evaluation, but are excluded
from model inputs unless a saved pipeline explicitly expects them.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


CSV_RELATIVE_PATH = Path("data") / "simulation dataset" / "simulation_timeline.csv"

MODEL_RELATIVE_PATHS = {
    "random_forest": Path("models") / "rf_4class_final.pkl",
    "camera": Path("models") / "isolation_forest_camera.pkl",
    "lightbulb": Path("models") / "isolation_forest_lightbulb.pkl",
    "plug": Path("models") / "isolation_forest_plug.pkl",
}

DEVICE_TO_DETECTOR = {
    "TP-Link Tapo Camera": "camera",
    "LIFX Lightbulb": "lightbulb",
    "Amazon Plug": "plug",
}

GROUND_TRUTH_COLUMNS = {
    "device",
    "traffic_type",
    "attack_scenario",
    "source_file",
    "simulation_batch",
    "simulation_time",
    "row_in_batch",
}


def _find_project_file(relative_path: Path) -> Path:
    """Find a project file relative to this module or its parent directory."""
    module_dir = Path(__file__).resolve().parent
    candidates = [
        module_dir / relative_path,
        module_dir.parent / relative_path,
        Path.cwd() / relative_path,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"Could not find required file: {relative_path}\nSearched:\n{searched}"
    )


def _pipeline_from_saved_object(saved_object: Any, model_name: str):
    """
    Extract a fitted estimator from the saved artifact.

    The Camera artifact is known to be a dictionary containing a 'model' key.
    The other three artifacts are expected to be fitted estimators/pipelines.
    """
    if isinstance(saved_object, dict):
        if "model" not in saved_object:
            raise ValueError(
                f"The saved {model_name} artifact is a dictionary but has no 'model' key."
            )
        return saved_object["model"]
    return saved_object


def _expected_features(model: Any, model_name: str) -> list[str]:
    """Return the raw input columns expected by a fitted sklearn pipeline."""
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None:
        raise ValueError(
            f"Cannot determine the expected input columns for {model_name}. "
            "The estimator has no feature_names_in_ attribute."
        )
    return list(feature_names)


@lru_cache(maxsize=1)
def load_assets() -> dict[str, Any]:
    """
    Load the CSV and all four models once per Python process.

    Returns a dictionary with:
      - data: simulation DataFrame
      - models: fitted estimators
      - features: expected input columns for each estimator
      - batches: ordered list of (batch label, batch DataFrame) pairs
      - batch_column: the column used to divide the replay into time steps
    """
    csv_path = _find_project_file(CSV_RELATIVE_PATH)
    data = pd.read_csv(csv_path)

    loaded_objects: dict[str, Any] = {}
    models: dict[str, Any] = {}
    features: dict[str, list[str]] = {}

    for name, relative_path in MODEL_RELATIVE_PATHS.items():
        model_path = _find_project_file(relative_path)
        loaded = joblib.load(model_path)
        loaded_objects[name] = loaded
        models[name] = _pipeline_from_saved_object(loaded, name)
        features[name] = _expected_features(models[name], name)

    # Fail early if any model input column is absent from the simulation CSV.
    for model_name, expected in features.items():
        missing = [column for column in expected if column not in data.columns]
        if missing:
            raise ValueError(
                f"The simulation CSV is missing {len(missing)} feature(s) "
                f"required by {model_name}: {missing}"
            )

    # Use the simulation timeline to drive playback. Fall back to batch ID.
    if "simulation_time" in data.columns:
        batch_column = "simulation_time"
    elif "simulation_batch" in data.columns:
        batch_column = "simulation_batch"
    else:
        raise ValueError(
            "The simulation CSV must contain 'simulation_time' or 'simulation_batch'."
        )

    # Sort by timeline and preserve row order within each batch.
    data = data.copy()
    data["_engine_original_order"] = range(len(data))
    data = data.sort_values(
        [batch_column, "_engine_original_order"], kind="stable"
    ).reset_index(drop=True)

    batches = []
    for batch_label, batch_df in data.groupby(batch_column, sort=True, dropna=False):
        batches.append((batch_label, batch_df.drop(columns="_engine_original_order").copy()))

    return {
        "csv_path": csv_path,
        "data": data.drop(columns="_engine_original_order"),
        "models": models,
        "saved_objects": loaded_objects,
        "features": features,
        "batches": batches,
        "batch_column": batch_column,
    }


def _run_isolation_forest(
    rows: pd.DataFrame,
    detector_name: str,
    assets: dict[str, Any],
) -> tuple[list[Any], list[float]]:
    """Run the chosen Isolation Forest and return predictions and scores."""
    model = assets["models"][detector_name]
    expected = assets["features"][detector_name]
    X = rows.loc[:, expected]

    predictions = model.predict(X)
    scores = model.decision_function(X)

    return predictions.tolist(), [float(score) for score in scores]


def process_batch(batch_df: pd.DataFrame, assets: dict[str, Any] | None = None) -> pd.DataFrame:
    """
    Run the Random Forest and device-specific Isolation Forests on one batch.

    The predicted class chooses the detector. If Random Forest predicts
    'Unknown' or an unrecognised class, detector prediction/score remain None.
    Ground-truth labels are copied to the output for evaluation only.
    """
    if assets is None:
        assets = load_assets()

    if batch_df.empty:
        return pd.DataFrame()

    models = assets["models"]
    rf = models["random_forest"]
    rf_features = assets["features"]["random_forest"]

    # Do not pass ground-truth metadata unless the fitted pipeline explicitly
    # lists a field as a model feature.
    X_rf = batch_df.loc[:, rf_features]
    predicted_devices = rf.predict(X_rf)

    probabilities = rf.predict_proba(X_rf)
    classes = list(rf.classes_)
    predicted_probabilities = [
        float(probabilities[row_index, classes.index(predicted_class)])
        for row_index, predicted_class in enumerate(predicted_devices)
    ]

    results = batch_df.copy()
    results["predicted_device"] = predicted_devices
    results["class_probability"] = predicted_probabilities
    results["detector_name"] = None
    results["anomaly_prediction"] = None
    results["anomaly_score"] = None
    results["anomaly_status"] = "Not evaluated"

    # Run each detector only on rows assigned to its corresponding device class.
    for device_name, detector_name in DEVICE_TO_DETECTOR.items():
        matching_indices = results.index[
            results["predicted_device"] == device_name
        ].tolist()
        if not matching_indices:
            continue

        detector_rows = results.loc[matching_indices]
        predictions, scores = _run_isolation_forest(
            detector_rows, detector_name, assets
        )

        results.loc[matching_indices, "detector_name"] = detector_name
        results.loc[matching_indices, "anomaly_prediction"] = predictions
        results.loc[matching_indices, "anomaly_score"] = scores
        results.loc[matching_indices, "anomaly_status"] = [
            "Anomaly" if prediction == -1 else "Normal"
            for prediction in predictions
        ]

    # Make unknown/unmapped predictions explicit in the UI.
    unmapped = results["detector_name"].isna()
    results.loc[unmapped, "anomaly_status"] = "Detector unavailable"

    # Add an explicit Boolean flag suitable for dashboard metrics.
    results["is_anomaly"] = results["anomaly_prediction"].map(
        lambda value: value == -1 if pd.notna(value) else False
    )

    # Restore original source row order within the batch.
    if "row_in_batch" in results.columns:
        results = results.sort_values("row_in_batch", kind="stable")

    return results.reset_index(drop=True)


def initial_simulation_state() -> dict[str, Any]:
    """Create a fresh, serialisable simulation state for a Streamlit session."""
    return {
        "batch_index": 0,
        "running": False,
        "processed_batches": 0,
        "results": pd.DataFrame(),
        "finished": False,
        "last_batch_label": None,
    }


def advance_one_batch(state: dict[str, Any], assets: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Process exactly one next batch and update the supplied session-state dict.

    This function does not implement a timer. The Streamlit page should call it
    once per scheduled tick while state['running'] is True.
    """
    if assets is None:
        assets = load_assets()

    if state.get("finished", False):
        return state

    batches = assets["batches"]
    batch_index = int(state.get("batch_index", 0))

    if batch_index >= len(batches):
        state["running"] = False
        state["finished"] = True
        return state

    batch_label, batch_df = batches[batch_index]
    new_results = process_batch(batch_df, assets)

    current_results = state.get("results")
    if current_results is None or current_results.empty:
        state["results"] = new_results
    else:
        state["results"] = pd.concat(
            [current_results, new_results], ignore_index=True
        )

    state["batch_index"] = batch_index + 1
    state["processed_batches"] = int(state.get("processed_batches", 0)) + 1
    state["last_batch_label"] = batch_label

    if state["batch_index"] >= len(batches):
        state["running"] = False
        state["finished"] = True

    return state


def reset_simulation_state(state: dict[str, Any]) -> dict[str, Any]:
    """Reset playback progress and remove all generated inference results."""
    state.clear()
    state.update(initial_simulation_state())
    return state

def summarize_results(results: pd.DataFrame | None) -> dict[str, Any]:
    """
    Return consistent dashboard metrics and chart-ready summaries from replay
    inference results. Empty or not-yet-started simulations return zero metrics.
    """
    if results is None or results.empty:
        return {
            "total_records": 0,
            "identified_records": 0,
            "unknown_records": 0,
            "unique_predicted_devices": 0,
            "anomalies": 0,
            "normal": 0,
            "detector_unavailable": 0,
            "class_counts": pd.Series(dtype="int64", name="count"),
            "anomaly_counts": pd.Series(dtype="int64", name="count"),
            "timeline": pd.DataFrame(
                columns=["simulation_time", "records", "anomalies", "unknown"]
            ),
        }

    total_records = int(len(results))
    predicted = results.get(
        "predicted_device", pd.Series(index=results.index, dtype="object")
    )
    anomaly_status = results.get(
        "anomaly_status", pd.Series(index=results.index, dtype="object")
    )

    unknown_records = int(predicted.eq("Unknown").sum())
    identified_records = int(
        predicted.notna().sum() - unknown_records
    )
    anomalies = int(anomaly_status.eq("Anomaly").sum())
    normal = int(anomaly_status.eq("Normal").sum())
    detector_unavailable = int(
        anomaly_status.eq("Detector unavailable").sum()
    )

    class_counts = predicted.fillna("Not classified").value_counts()
    class_counts.name = "count"
    anomaly_counts = anomaly_status.fillna("Not evaluated").value_counts()
    anomaly_counts.name = "count"

    time_column = (
        "simulation_time"
        if "simulation_time" in results.columns
        else "simulation_batch"
        if "simulation_batch" in results.columns
        else None
    )
    if time_column is not None:
        timeline_source = results.copy()
        timeline_source["_is_anomaly"] = anomaly_status.eq("Anomaly").astype(int)
        timeline_source["_is_unknown"] = predicted.eq("Unknown").astype(int)
        timeline = (
            timeline_source.groupby(time_column, dropna=False)
            .agg(
                records=("predicted_device", "size"),
                anomalies=("_is_anomaly", "sum"),
                unknown=("_is_unknown", "sum"),
            )
            .reset_index()
            .rename(columns={time_column: "simulation_time"})
            .sort_values("simulation_time", kind="stable")
        )
    else:
        timeline = pd.DataFrame(
            columns=["simulation_time", "records", "anomalies", "unknown"]
        )

    return {
        "total_records": total_records,
        "identified_records": identified_records,
        "unknown_records": unknown_records,
        "unique_predicted_devices": int(
            predicted[predicted.notna() & predicted.ne("Unknown")].nunique()
        ),
        "anomalies": anomalies,
        "normal": normal,
        "detector_unavailable": detector_unavailable,
        "class_counts": class_counts,
        "anomaly_counts": anomaly_counts,
        "timeline": timeline,
    }

