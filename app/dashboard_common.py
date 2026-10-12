"""Shared simulation controls and rendering for the IoT monitoring dashboard."""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from simulation_engine import (
    advance_one_batch,
    initial_simulation_state,
    load_assets,
    reset_simulation_state,
    summarize_results,
)

STATE_KEY = "iot_simulation_state"
BATCH_INTERVAL_SECONDS = 10.0


def _get_state():
    if STATE_KEY not in st.session_state:
        st.session_state[STATE_KEY] = initial_simulation_state()
    state = st.session_state[STATE_KEY]

    # Add timing fields for sessions created by an older version of the app.
    state.setdefault("next_batch_at", None)
    state.setdefault("remaining_until_batch", BATCH_INTERVAL_SECONDS)
    return state


def _fmt_percent(value):
    return f"{value:.1%}" if pd.notna(value) else "—"


def _fmt_duration(seconds):
    seconds = max(0, int(seconds))
    minutes, secs = divmod(seconds, 60)
    return f"{minutes:02d}:{secs:02d}"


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
            disabled=state.get("running", False) or state.get("finished", False),
            key="simulation_start",
        ):
            state["running"] = True
            remaining = float(state.get("remaining_until_batch", BATCH_INTERVAL_SECONDS))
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
                    0.0, float(state["next_batch_at"]) - now
                )
            state["running"] = False
            state["next_batch_at"] = None
            st.rerun(scope="fragment")

    with right:
        if st.button("↺ Reset", use_container_width=True, key="simulation_reset"):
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
    st.progress(
        processed / total_batches if total_batches else 0.0,
        text=f"Batch {processed} of {total_batches}",
    )

    now = time.monotonic()
    if state.get("running") and state.get("next_batch_at") is not None:
        until_next = max(0.0, float(state["next_batch_at"]) - now)
    elif state.get("running"):
        until_next = float(state.get("remaining_until_batch", BATCH_INTERVAL_SECONDS))
    else:
        until_next = float(state.get("remaining_until_batch", BATCH_INTERVAL_SECONDS))

    if state.get("finished"):
        st.metric("Next Batch In", "Complete")
    elif processed == 0 and not state.get("running"):
        st.metric("Next Batch In", _fmt_duration(BATCH_INTERVAL_SECONDS))
    else:
        st.metric("Next Batch In", _fmt_duration(until_next))

    if processed:
        st.caption(f"Latest simulation timestamp: {state.get('last_batch_label')}")


@st.fragment(run_every="1s")
def render_simulation_page(page_name: str):
    """Render one page; refresh every second for timing and scheduled playback."""
    try:
        assets = load_assets()
    except Exception as exc:
        st.error("The simulation assets could not be loaded.")
        st.exception(exc)
        st.info("Check that the CSV and saved model files are in the expected project folders.")
        return

    state = _get_state()

    st.title({
        "overview": "Overview",
        "inventory": "Device Inventory",
        "alerts": "Anomaly Alerts",
    }[page_name])
    st.caption("IoT device fingerprinting and anomaly detection · CSV replay simulation")

    # IMPORTANT: handle button clicks before processing a scheduled batch. This
    # prevents the Pause click's rerun from advancing one extra batch.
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
            # Schedule the next batch relative to this tick; never catch up by
            # processing multiple batches after a delayed rerun.
            state["next_batch_at"] = now + BATCH_INTERVAL_SECONDS
            state["remaining_until_batch"] = BATCH_INTERVAL_SECONDS
        st.rerun(scope="fragment")

    results = state.get("results", pd.DataFrame())
    summary = summarize_results(results)

    if results.empty:
        st.info("The replay has not processed any records yet. Select **Start** to begin.")

    if page_name == "overview":
        _render_overview(state, summary)
    elif page_name == "inventory":
        _render_inventory(results, summary)
    else:
        _render_alerts(results, summary)


def _render_overview(state, summary):
    total, identified, unknown, anomalies = st.columns(4, border=True)
    total.metric("Records Processed", summary["total_records"])
    identified.metric("Identified Records", summary["identified_records"])
    unknown.metric("Unknown Predictions", summary["unknown_records"])
    anomalies.metric("Model-Flagged Anomalies", summary["anomalies"])

    total_records = summary["total_records"]
    if total_records:
        rate = summary["identified_records"] / total_records
        st.caption(f"Identification rate among processed records: {_fmt_percent(rate)}")

    st.subheader("Network Traffic Replay")
    timeline = summary["timeline"]
    if not timeline.empty:
        chart = timeline.set_index("simulation_time")[["records", "anomalies", "unknown"]]
        st.line_chart(chart, x_label="Simulation time", y_label="Record count")
    else:
        st.caption("The timeline chart will populate as batches are processed.")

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


def _render_inventory(results, summary):
    st.caption("Rows are observations from the replay, not unique physical devices. Classification probability is the model's predicted class probability, not a calibrated guarantee.")
    if results.empty:
        return

    if "predicted_device" in results.columns:
        grouped = results.groupby("predicted_device", dropna=False).agg(
            Records=("predicted_device", "size"),
            Mean_Classification_Probability=("class_probability", "mean"),
            Anomalies=("is_anomaly", "sum"),
        ).reset_index().rename(columns={
            "predicted_device": "Predicted Device",
            "Records": "Records",
            "Mean_Classification_Probability": "Mean Class Probability",
            "Anomalies": "Flagged Anomalies",
        })
        grouped["Mean Class Probability"] = grouped["Mean Class Probability"].map(_fmt_percent)
        st.subheader("Device Summary")
        st.dataframe(grouped, hide_index=True, use_container_width=True)

    st.subheader("Processed Traffic Records")
    columns = [
        "simulation_time", "row_in_batch", "predicted_device", "class_probability",
        "detector_name", "anomaly_status", "anomaly_score", "device", "traffic_type",
    ]
    columns = [column for column in columns if column in results.columns]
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
    st.dataframe(display, hide_index=True, use_container_width=True)


def _render_alerts(results, summary):
    critical, normal, unavailable, attack_labels = st.columns(4, border=True)
    critical.metric("Model-Flagged Anomalies", summary["anomalies"])
    normal.metric("Classified as Normal", summary["normal"])
    unavailable.metric("Detector Unavailable", summary["detector_unavailable"])

    attack_count = 0
    if not results.empty and "traffic_type" in results.columns:
        attack_count = int(results["traffic_type"].astype(str).str.lower().eq("attack").sum())
    attack_labels.metric("Attack-Labelled Records", attack_count,
                         help="Ground-truth CSV label for evaluation only; not a model output.")

    st.subheader("Anomaly Timeline")
    timeline = summary["timeline"]
    if not timeline.empty:
        st.line_chart(timeline.set_index("simulation_time")[["anomalies", "unknown"]],
                      x_label="Simulation time", y_label="Record count")

    st.subheader("Flagged Records")
    if results.empty:
        return
    flagged = results.loc[results["anomaly_status"].eq("Anomaly")].copy()
    if flagged.empty:
        st.info("No records have been flagged as anomalous so far. This reflects current model outputs; it does not mean all traffic is safe.")
    else:
        columns = [
            "simulation_time", "row_in_batch", "predicted_device", "detector_name",
            "anomaly_score", "traffic_type", "attack_scenario", "source_file",
        ]
        columns = [column for column in columns if column in flagged.columns]
        st.dataframe(flagged[columns].rename(columns={
            "simulation_time": "Simulation Time",
            "row_in_batch": "Row in Batch",
            "predicted_device": "Predicted Device",
            "detector_name": "Detector",
            "anomaly_score": "Anomaly Score",
            "traffic_type": "Ground-Truth Traffic Label (Evaluation)",
            "attack_scenario": "Ground-Truth Attack Scenario (Evaluation)",
            "source_file": "Source File",
        }), hide_index=True, use_container_width=True)

    with st.expander("All processed records and detector outcomes"):
        columns = [
            "simulation_time", "row_in_batch", "predicted_device", "class_probability",
            "detector_name", "anomaly_prediction", "anomaly_score", "anomaly_status",
            "traffic_type", "attack_scenario",
        ]
        columns = [column for column in columns if column in results.columns]
        st.dataframe(results[columns], hide_index=True, use_container_width=True)
