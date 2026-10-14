"""Shared simulation controls and rendering for the IoT monitoring dashboard."""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from simulation_engine import (
    advance_one_batch,
    initial_simulation_state,
    load_assets,
    reset_simulation_state,
    summarize_results,
)


STATE_KEY = "iot_simulation_state"
BATCH_INTERVAL_SECONDS = 5.0

# Used to explain how model evaluation metrics are calculated.
EVALUATION_CAPTION = (
    "Metrics are calculated from processed records only and update as "
    "the simulation progresses. Final evaluation results are available "
    "after the replay completes."
)


# ============================================================
# General helper functions
# ============================================================

def _get_state():
    """Get or initialise the simulation state."""

    if STATE_KEY not in st.session_state:
        st.session_state[STATE_KEY] = initial_simulation_state()

    state = st.session_state[STATE_KEY]

    # Add timing fields for sessions created by an older version.
    state.setdefault("next_batch_at", None)
    state.setdefault("remaining_until_batch", BATCH_INTERVAL_SECONDS)

    return state


def _fmt_percent(value):
    """Format a numeric value as a percentage."""

    if value is None or pd.isna(value):
        return "—"

    return f"{value:.1%}"


def _fmt_duration(seconds):
    """Format seconds as MM:SS."""

    seconds = max(0, int(seconds))
    minutes, secs = divmod(seconds, 60)

    return f"{minutes:02d}:{secs:02d}"


# ============================================================
# Random Forest evaluation
# ============================================================

def _classification_metrics(results):
    """
    Evaluate Random Forest device classification against ground truth.

    Ground truth:
        device

    Model prediction:
        predicted_device

    Unknown predictions are retained because they represent the
    classifier's actual output and should count when evaluating
    device classification.
    """

    required = {"device", "predicted_device"}

    if results.empty or not required.issubset(results.columns):
        return None

    df = results[["device", "predicted_device"]].dropna().copy()

    if df.empty:
        return None

    y_true = df["device"].astype(str).str.strip()
    y_pred = df["predicted_device"].astype(str).str.strip()

    # Include all labels present in either the ground truth or predictions.
    labels = sorted(set(y_true) | set(y_pred))

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    return {
        "total": len(df),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        ),
        "labels": labels,
        "confusion_matrix": matrix,
        "unknown_count": int(y_pred.eq("Unknown").sum()),
    }


def _render_classification_metrics(results):
    """Display Random Forest performance cards and confusion matrix."""

    st.subheader("Random Forest Model Performance")

    metrics = _classification_metrics(results)

    if metrics is None:
        st.info(
            "Classification metrics will appear after records with "
            "ground-truth device labels have been processed."
        )
        return

    # Performance cards.
    accuracy, precision, recall, f1 = st.columns(4, border=True)

    accuracy.metric(
        "Accuracy",
        _fmt_percent(metrics["accuracy"]),
    )

    precision.metric(
        "Weighted Precision",
        _fmt_percent(metrics["precision"]),
    )

    recall.metric(
        "Weighted Recall",
        _fmt_percent(metrics["recall"]),
    )

    f1.metric(
        "Weighted F1-score",
        _fmt_percent(metrics["f1"]),
    )

    unknown_count = metrics["unknown_count"]
    total = metrics["total"]

    unknown_rate = unknown_count / total if total else 0.0

    unknown_col, evaluated_col = st.columns(2, border=True)

    unknown_col.metric(
        "Unknown Prediction Rate",
        _fmt_percent(unknown_rate),
        help=(
            "Percentage of processed records for which the Random Forest "
            "predicted Unknown."
        ),
    )

    evaluated_col.metric(
        "Records Evaluated",
        total,
    )

    st.caption(
        "Classification metrics compare the predicted device against "
        "the ground-truth device label. Unknown predictions are retained "
        "and count as incorrect when the ground-truth device is a known device."
    )

    st.caption(EVALUATION_CAPTION)

    # Confusion matrix.
    with st.expander("View Random Forest confusion matrix"):
        matrix = pd.DataFrame(
            metrics["confusion_matrix"],
            index=metrics["labels"],
            columns=metrics["labels"],
        )

        matrix.index.name = "Ground Truth"
        matrix.columns.name = "Predicted Device"

        st.dataframe(
            matrix,
            use_container_width=True,
        )

        st.caption(
            "Rows represent ground-truth devices. Columns represent "
            "Random Forest predictions. Values on the diagonal are "
            "correct classifications; off-diagonal values are errors."
        )


# ============================================================
# Anomaly detection evaluation
# ============================================================

def _anomaly_metrics(results):
    """
    Evaluate anomaly detection against ground-truth traffic labels.

    Ground truth:
        traffic_type: attack or benign

    Detector output:
        anomaly_status: Anomaly, Normal, or Detector unavailable

    Records without a usable detector result are excluded from the
    conditional confusion matrix but included in availability metrics.
    """

    required = {"traffic_type", "anomaly_status"}

    if results.empty or not required.issubset(results.columns):
        return None

    df = results.copy()

    truth = (
        df["traffic_type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    status = (
        df["anomaly_status"]
        .astype(str)
        .str.strip()
    )

    valid_truth = truth.isin(["attack", "benign"])

    is_attack = truth.eq("attack")
    is_benign = truth.eq("benign")

    evaluated_mask = (
        valid_truth
        & status.isin(["Anomaly", "Normal"])
    )

    evaluated = df.loc[evaluated_mask].copy()

    evaluated_truth = (
        evaluated["traffic_type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    evaluated_status = (
        evaluated["anomaly_status"]
        .astype(str)
        .str.strip()
    )

    attack = evaluated_truth.eq("attack")
    benign = evaluated_truth.eq("benign")

    predicted_anomaly = evaluated_status.eq("Anomaly")
    predicted_normal = evaluated_status.eq("Normal")

    # Confusion matrix counts.
    tp = int((attack & predicted_anomaly).sum())
    fn = int((attack & predicted_normal).sum())
    fp = int((benign & predicted_anomaly).sum())
    tn = int((benign & predicted_normal).sum())

    # All records with valid ground-truth labels, including unavailable.
    total_attacks = int(is_attack.sum())
    total_benign = int(is_benign.sum())
    total_valid_records = int(valid_truth.sum())

    unavailable_mask = (
        valid_truth
        & ~status.isin(["Anomaly", "Normal"])
    )

    unavailable = int(unavailable_mask.sum())

    # Conditional metrics: only records evaluated by a detector.
    attack_recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else None
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else None
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else None
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if (2 * tp + fp + fn) > 0
        else None
    )

    # Availability: proportion receiving a usable detector result.
    availability = (
        len(evaluated) / total_valid_records
        if total_valid_records > 0
        else None
    )

    attack_availability = (
        (tp + fn) / total_attacks
        if total_attacks > 0
        else None
    )

    benign_availability = (
        (tn + fp) / total_benign
        if total_benign > 0
        else None
    )

    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "evaluated": len(evaluated),
        "unavailable": unavailable,
        "total": total_valid_records,
        "total_attacks": total_attacks,
        "total_benign": total_benign,
        "recall": attack_recall,
        "precision": precision,
        "specificity": specificity,
        "f1": f1,
        "availability": availability,
        "attack_availability": attack_availability,
        "benign_availability": benign_availability
    }


def _render_anomaly_metrics(results):
    """Display anomaly detection metrics and the confusion matrix."""

    st.subheader("Anomaly Detection Performance")

    metrics = _anomaly_metrics(results)

    if metrics is None:
        st.info(
            "Anomaly evaluation metrics will appear after records with "
            "ground-truth traffic labels have been processed."
        )
        return

    # Main performance cards.
    recall, precision, specificity, f1 = st.columns(4, border=True)

    recall.metric(
        "Attack Recall",
        _fmt_percent(metrics["recall"]),
        help=(
            "Percentage of evaluated attacks that the anomaly detector "
            "correctly flagged."
        ),
    )

    precision.metric(
        "Precision",
        _fmt_percent(metrics["precision"]),
        help=(
            "Percentage of flagged anomalies that have an attack "
            "ground-truth label."
        ),
    )

    specificity.metric(
        "Specificity",
        _fmt_percent(metrics["specificity"]),
        help=(
            "Percentage of evaluated benign records correctly "
            "classified as normal."
        ),
    )

    f1.metric(
        "F1-score",
        _fmt_percent(metrics["f1"]),
        help="Harmonic mean of attack precision and recall.",
    )

    st.caption(
        "Ground-truth traffic labels are used for evaluation only; "
        "they are not model predictions."
    )

    st.caption(EVALUATION_CAPTION)

    # Confusion matrix.
    with st.expander("View anomaly detection confusion matrix"):
        matrix = pd.DataFrame(
            [
                [metrics["tp"], metrics["fn"]],
                [metrics["fp"], metrics["tn"]],
            ],
            index=["Attack", "Benign"],
            columns=["Predicted Anomaly", "Predicted Normal"],
        )

        matrix.index.name = "Ground Truth"

        st.dataframe(
            matrix,
            use_container_width=True,
        )

        st.caption(
            "TP = attack flagged as anomalous. FN = attack classified as normal. "
            "FP = benign record flagged as anomalous. TN = benign record "
            "classified as normal. Detector-unavailable records are excluded "
            "from this matrix."
        )


def _render_detector_comparison(results):
    """Show anomaly detection outcomes for each device-specific detector."""

    required = {
        "detector_name",
        "traffic_type",
        "anomaly_status",
    }

    if results.empty or not required.issubset(results.columns):
        return

    st.subheader("Performance by Detector")

    df = results.copy()

    df["traffic_type"] = (
        df["traffic_type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["anomaly_status"] = (
        df["anomaly_status"]
        .astype(str)
        .str.strip()
    )

    df["detector_name"] = (
        df["detector_name"]
        .fillna("No detector")
        .astype(str)
        .str.strip()
    )

    # Only include rows with a valid ground-truth label and a usable
    # detector output when calculating TP, FN, FP and TN.
    evaluated = df.loc[
        df["traffic_type"].isin(["attack", "benign"])
        & df["anomaly_status"].isin(["Anomaly", "Normal"])
    ].copy()

    if evaluated.empty:
        st.info(
            "Detector-level metrics will appear after detectors have "
            "evaluated records."
        )
        return

    rows = []

    for detector, group in evaluated.groupby("detector_name"):
        attack = group["traffic_type"].eq("attack")
        benign = group["traffic_type"].eq("benign")

        anomaly = group["anomaly_status"].eq("Anomaly")
        normal = group["anomaly_status"].eq("Normal")

        tp = int((attack & anomaly).sum())
        fn = int((attack & normal).sum())
        fp = int((benign & anomaly).sum())
        tn = int((benign & normal).sum())

        detector_attack_recall = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else None
        )

        detector_precision = (
            tp / (tp + fp)
            if (tp + fp) > 0
            else None
        )

        detector_specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else None
        )

        rows.append({
            "Detector": detector,
            "Evaluated Records": len(group),
            "Attacks Detected (TP)": tp,
            "Attacks Missed (FN)": fn,
            "Benign False Positives (FP)": fp,
            "Benign Correctly Normal (TN)": tn,
            "Attack Recall": _fmt_percent(detector_attack_recall),
            "Precision": _fmt_percent(detector_precision),
            "Specificity": _fmt_percent(detector_specificity),
        })

    comparison = pd.DataFrame(rows)

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "These metrics describe records routed to each detector. They do not "
        "measure the detector's performance on every record belonging to that "
        "ground-truth device, because the Random Forest determines routing."
    )


# ============================================================
# Simulation controls
# ============================================================

def _handle_controls(assets, state):
    """Handle button actions before any batch advancement is considered."""

    total_batches = len(assets["batches"])
    processed = int(state.get("processed_batches", 0))
    now = time.monotonic()

    st.subheader("Simulation Controls")

    left, middle, right, status_col = st.columns([1, 1, 1, 2])

    with left:
        if st.button(
            "▶ Start",
            use_container_width=True,
            disabled=state.get("running", False)
            or state.get("finished", False),
            key="simulation_start",
        ):
            state["running"] = True

            remaining = float(
                state.get(
                    "remaining_until_batch",
                    BATCH_INTERVAL_SECONDS,
                )
            )

            state["next_batch_at"] = now + max(0.0, remaining)

            st.rerun(scope="fragment")

    with middle:
        if st.button(
            "⏸ Pause",
            use_container_width=True,
            disabled=not state.get("running", False),
            key="simulation_pause",
        ):
            # Preserve the countdown to the next batch.
            if state.get("next_batch_at") is not None:
                state["remaining_until_batch"] = max(
                    0.0,
                    float(state["next_batch_at"]) - now,
                )

            state["running"] = False
            state["next_batch_at"] = None

            st.rerun(scope="fragment")

    with right:
        if st.button(
            "↺ Reset",
            use_container_width=True,
            key="simulation_reset",
        ):
            reset_simulation_state(state)

            state.update({
                "next_batch_at": None,
                "remaining_until_batch": BATCH_INTERVAL_SECONDS,
            })

            st.rerun(scope="fragment")

    with status_col:
        if state.get("finished"):
            st.success("Replay complete")
        elif state.get("running"):
            st.info("Playing · one batch every 10 seconds")
        elif processed:
            st.warning("Paused")
        else:
            st.caption("Ready to replay the CSV timeline")

    processed = int(state.get("processed_batches", 0))

    progress_value = (
        min(processed / total_batches, 1.0)
        if total_batches > 0
        else 0.0
    )

    st.progress(
        progress_value,
        text=f"Batch {min(processed, total_batches)} of {total_batches}",
    )

    now = time.monotonic()

    if (
        state.get("running")
        and state.get("next_batch_at") is not None
    ):
        until_next = max(
            0.0,
            float(state["next_batch_at"]) - now,
        )
    elif state.get("running"):
        until_next = float(
            state.get(
                "remaining_until_batch",
                BATCH_INTERVAL_SECONDS,
            )
        )
    else:
        until_next = float(
            state.get(
                "remaining_until_batch",
                BATCH_INTERVAL_SECONDS,
            )
        )

    if state.get("finished"):
        st.metric("Next Batch In", "Complete")
    elif processed == 0 and not state.get("running"):
        st.metric(
            "Next Batch In",
            _fmt_duration(BATCH_INTERVAL_SECONDS),
        )
    else:
        st.metric(
            "Next Batch In",
            _fmt_duration(until_next),
        )

    if processed:
        st.caption(
            f"Latest simulation timestamp: {state.get('last_batch_label')}"
        )


# ============================================================
# Main simulation page renderer
# ============================================================

@st.fragment(run_every="1s")
def render_simulation_page(page_name: str):
    """Render one page; refresh every second for timing and playback."""

    try:
        assets = load_assets()

    except Exception as exc:
        st.error("The simulation assets could not be loaded.")
        st.exception(exc)

        st.info(
            "Check that the CSV and saved model files are in the "
            "expected project folders."
        )

        return

    state = _get_state()

    st.title({
        "overview": "Overview",
        "inventory": "Device Inventory",
        "alerts": "Anomaly Alerts",
    }[page_name])

    st.caption(
        "IoT device fingerprinting and anomaly detection · CSV replay simulation"
    )

    # Handle button clicks before considering scheduled batch advancement.
    # This prevents a Pause click from advancing an extra batch.
    _handle_controls(assets, state)

    now = time.monotonic()

    if (
        state.get("running")
        and not state.get("finished")
        and state.get("next_batch_at") is not None
        and now >= float(state["next_batch_at"])
    ):
        advance_one_batch(state, assets)

        if state.get("finished"):
            state["running"] = False
            state["next_batch_at"] = None
            state["remaining_until_batch"] = 0.0

        else:
            # Schedule the next batch relative to this tick.
            # Do not process multiple batches after a delayed rerun.
            state["next_batch_at"] = now + BATCH_INTERVAL_SECONDS
            state["remaining_until_batch"] = BATCH_INTERVAL_SECONDS

        st.rerun(scope="fragment")

    results = state.get("results", pd.DataFrame())
    summary = summarize_results(results)

    if results.empty:
        st.info(
            "The replay has not processed any records yet. "
            "Select **Start** to begin."
        )

    if page_name == "overview":
        _render_overview(state, summary)

    elif page_name == "inventory":
        _render_inventory(results, summary)

    else:
        _render_alerts(results, summary)


# ============================================================
# Overview page
# ============================================================

def _render_overview(state, summary):
    """Render the simulation overview."""

    total, identified, unknown, anomalies = st.columns(
        4,
        border=True,
    )

    total.metric(
        "Records Processed",
        summary["total_records"],
    )

    identified.metric(
        "Identified Records",
        summary["identified_records"],
    )

    unknown.metric(
        "Unknown Predictions",
        summary["unknown_records"],
    )

    anomalies.metric(
        "Model-Flagged Anomalies",
        summary["anomalies"],
    )

    total_records = summary["total_records"]

    if total_records:
        rate = summary["identified_records"] / total_records

        st.caption(
            f"Identification rate among processed records: "
            f"{_fmt_percent(rate)}"
        )

    st.subheader("Network Traffic Replay")

    timeline = summary["timeline"]

    if not timeline.empty:
        chart = timeline.set_index("simulation_time")[
            ["records", "anomalies", "unknown"]
        ]

        st.line_chart(
            chart,
            x_label="Simulation time",
            y_label="Record count",
        )

    else:
        st.caption(
            "The timeline chart will populate as batches are processed."
        )

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Predicted Device Types")

        counts = summary["class_counts"]

        if not counts.empty:
            st.bar_chart(counts)

        else:
            st.caption("No prediction results yet.")

    with c2:
        st.subheader("Anomaly Evaluation Status")

        counts = summary["anomaly_counts"]

        if not counts.empty:
            st.bar_chart(counts)

        else:
            st.caption("No detector results yet.")

    if state.get("finished"):
        st.success("All CSV batches have been processed.")


# ============================================================
# Device Inventory page
# ============================================================

def _render_inventory(results, summary):
    """Render Random Forest metrics, device summaries and records."""

    st.caption(
        "Rows are observations from the replay, not unique physical devices. "
        "Classification probability is the model's predicted class "
        "probability, not a calibrated guarantee."
    )

    if results.empty:
        return

    # Random Forest evaluation cards and confusion matrix.
    _render_classification_metrics(results)

    # Device summary.
    if "predicted_device" in results.columns:
        st.subheader("Device Summary")

        grouped = results.groupby(
            "predicted_device",
            dropna=False,
        ).agg(
            Records=("predicted_device", "size"),
            Mean_Classification_Probability=(
                "class_probability",
                "mean",
            ),
            Anomalies=("is_anomaly", "sum"),
        ).reset_index().rename(columns={
            "predicted_device": "Predicted Device",
            "Records": "Records",
            "Mean_Classification_Probability": "Mean Class Probability",
            "Anomalies": "Flagged Anomalies",
        })

        grouped["Mean Class Probability"] = (
            grouped["Mean Class Probability"].map(_fmt_percent)
        )

        st.dataframe(
            grouped,
            hide_index=True,
            use_container_width=True,
        )

    # Processed traffic records.
    st.subheader("Processed Traffic Records")

    columns = [
        "simulation_time",
        "row_in_batch",
        "predicted_device",
        "class_probability",
        "detector_name",
        "anomaly_status",
        "anomaly_score",
        "device",
        "traffic_type",
    ]

    columns = [
        column
        for column in columns
        if column in results.columns
    ]

    display = results.loc[:, columns].copy()

    display = display.rename(columns={
        "simulation_time": "Simulation Time",
        "row_in_batch": "Row in Batch",
        "predicted_device": "Predicted Device",
        "class_probability": "Class Probability",
        "detector_name": "Detector",
        "anomaly_status": "Anomaly Status",
        "anomaly_score": "Anomaly Score",
        "device": "Ground-Truth Device (Evaluation)",
        "traffic_type": "Ground-Truth Traffic Label (Evaluation)",
    })

    st.dataframe(
        display,
        hide_index=True,
        use_container_width=True,
    )


# ============================================================
# Anomaly Alerts page
# ============================================================

def _render_alerts(results, summary):
    """Render anomaly metrics, detector comparisons and flagged records."""

    # Existing summary cards.
    critical, normal, unavailable, attack_labels = st.columns(
        4,
        border=True,
    )

    critical.metric(
        "Model-Flagged Anomalies",
        summary["anomalies"],
    )

    normal.metric(
        "Classified as Normal",
        summary["normal"],
    )

    unavailable.metric(
        "Detector Unavailable",
        summary["detector_unavailable"],
    )

    attack_count = 0

    if (
        not results.empty
        and "traffic_type" in results.columns
    ):
        attack_count = int(
            results["traffic_type"]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("attack")
            .sum()
        )

    attack_labels.metric(
        "Attack-Labelled Records",
        attack_count,
        help=(
            "Ground-truth CSV label for evaluation only; "
            "not a model output."
        ),
    )

    if results.empty:
        return

    # Anomaly evaluation cards and confusion matrix.
    _render_anomaly_metrics(results)

    # Compare the device-specific detectors.
    _render_detector_comparison(results)

    # Anomaly timeline.
    st.subheader("Anomaly Timeline")

    timeline = summary["timeline"]

    if not timeline.empty:
        st.line_chart(
            timeline.set_index("simulation_time")[
                ["anomalies", "unknown"]
            ],
            x_label="Simulation time",
            y_label="Record count",
        )

    # Flagged records.
    st.subheader("Flagged Records")

    flagged = results.loc[
        results["anomaly_status"].eq("Anomaly")
    ].copy()

    if flagged.empty:
        st.info(
            "No records have been flagged as anomalous so far. "
            "This reflects current model outputs; it does not mean "
            "all traffic is safe."
        )

    else:
        columns = [
            "simulation_time",
            "row_in_batch",
            "predicted_device",
            "detector_name",
            "anomaly_score",
            "traffic_type",
            "attack_scenario",
            "source_file",
        ]

        columns = [
            column
            for column in columns
            if column in flagged.columns
        ]

        display = flagged[columns].rename(columns={
            "simulation_time": "Simulation Time",
            "row_in_batch": "Row in Batch",
            "predicted_device": "Predicted Device",
            "detector_name": "Detector",
            "anomaly_score": "Anomaly Score",
            "traffic_type": "Ground-Truth Traffic Label (Evaluation)",
            "attack_scenario": "Ground-Truth Attack Scenario (Evaluation)",
            "source_file": "Source File",
        })

        st.dataframe(
            display,
            hide_index=True,
            use_container_width=True,
        )

    # Expandable table containing all processed detector outcomes.
    with st.expander("All processed records and detector outcomes"):
        columns = [
            "simulation_time",
            "row_in_batch",
            "predicted_device",
            "class_probability",
            "detector_name",
            "anomaly_prediction",
            "anomaly_score",
            "anomaly_status",
            "traffic_type",
            "attack_scenario",
        ]

        columns = [
            column
            for column in columns
            if column in results.columns
        ]

        display = results[columns].rename(columns={
            "simulation_time": "Simulation Time",
            "row_in_batch": "Row in Batch",
            "predicted_device": "Predicted Device",
            "class_probability": "Class Probability",
            "detector_name": "Detector",
            "anomaly_prediction": "Anomaly Prediction",
            "anomaly_score": "Anomaly Score",
            "anomaly_status": "Anomaly Status",
            "traffic_type": "Ground-Truth Traffic Label (Evaluation)",
            "attack_scenario": "Ground-Truth Attack Scenario (Evaluation)",
        })

        st.dataframe(
            display,
            hide_index=True,
            use_container_width=True,
        )