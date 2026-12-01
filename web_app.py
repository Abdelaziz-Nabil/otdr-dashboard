import os
import json
import tempfile
from datetime import datetime

# Prevent Tkinter/GUI backend crashes on headless web servers when importing program.py
import matplotlib
matplotlib.use("Agg")

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from program import (
    process_pdf,
    get_events,
    analyze_events,
    filter_events,
)

# ==========================================
# PAGE CONFIGURATION & STYLING
# ==========================================
st.set_page_config(
    page_title="Fiber Events Analytics & Inspection Dashboard",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .log-box {
            background-color: #141414;
            color: #d1d5db;
            font-family: monospace;
            font-size: 12px;
            padding: 10px;
            border-radius: 6px;
            border: 1px solid #333;
            height: 220px;
            overflow-y: auto;
            white-space: pre-wrap;
        }
        div[data-testid="stMetric"] {
            background-color: #1e1e1e;
            border: 1px solid #333;
            padding: 12px 16px;
            border-radius: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================
def init_state():
    defaults = {
        "all_data": [],
        "clustered_events": None,
        "event_summary": None,
        "logs": ["Ready to Start..."],
        "loss_threshold": 0.2,
        "min_distance": 0.0,
        "max_distance": 60.0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def add_log(message: str):
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.logs.append(f"[{timestamp}] > {message}")


init_state()

# ==========================================
# INTERACTIVE PLOTLY CHARTS (Dark Theme)
# ==========================================
def build_average_loss_chart(event_summary: pd.DataFrame, min_pos: float, max_pos: float):
    filtered = filter_events(
        event_summary,
        x_ax="position_km",
        y_ax="Average_Loss_dB",
        max_position=max_pos,
        min_position=min_pos,
        min_loss=0,
    )

    fig = go.Figure()
    if not filtered.empty:
        # Alternate text position above/below like add_event_labels()
        text_positions = [
            "top center" if i % 2 == 0 else "bottom center"
            for i in range(len(filtered))
        ]
        fig.add_trace(
            go.Scatter(
                x=filtered["position_km"],
                y=filtered["Average_Loss_dB"],
                mode="lines+markers+text",
                line=dict(color="#a3dbf3", width=2),
                marker=dict(size=7, color="#a3dbf3"),
                text=[f"{x:.2f} km" for x in filtered["position_km"]],
                textposition=text_positions,
                textfont=dict(size=10, color="#d1d5db"),
                hovertemplate=(
                    "<b>Position:</b> %{x:.3f} km<br>"
                    "<b>Avg Loss:</b> %{y:.3f} dB<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=f"Events Profile — {min_pos} - {max_pos} km",
        xaxis_title="Position / Length (km)",
        yaxis_title="Average Loss (dB)",
        xaxis=dict(range=[min_pos, max_pos], gridcolor="rgba(128,128,128,0.2)"),
        yaxis=dict(gridcolor="rgba(128,128,128,0.2)"),
        plot_bgcolor="#1C1C1C",
        paper_bgcolor="#2b2b2b",
        font=dict(color="white"),
        margin=dict(l=40, r=20, t=50, b=40),
        height=420,
    )
    return fig


def build_otdr_events_chart(event_summary: pd.DataFrame, min_pos: float, max_pos: float):
    df = event_summary[
        (event_summary["position_km"] < max_pos)
        & (event_summary["position_km"] > min_pos)
    ].copy()
    df = df.sort_values("position_km").reset_index(drop=True)

    fig = go.Figure()
    if not df.empty:
        df["good"] = (
            df["number_of_events"] - df["loss_above_threshold"] - df["missing_loss"]
        ).clip(lower=0)
        x_labels = [f"{p:.3f}" for p in df["position_km"]]

        fig.add_trace(
            go.Bar(name="Good", x=x_labels, y=df["good"], marker_color="#22c55e")
        )
        fig.add_trace(
            go.Bar(name="Fiber Cut", x=x_labels, y=df["missing_loss"], marker_color="#ef4444")
        )
        fig.add_trace(
            go.Bar(
                name="Loss Above Threshold",
                x=x_labels,
                y=df["loss_above_threshold"],
                marker_color="#f59e0b",
            )
        )

    fig.update_layout(
        barmode="stack",
        title="OTDR Events by Position",
        xaxis_title="Position (km)",
        yaxis_title="Number of Events",
        xaxis=dict(tickangle=-90, type="category"),
        yaxis=dict(gridcolor="rgba(128,128,128,0.2)"),
        plot_bgcolor="#1C1C1C",
        paper_bgcolor="#2b2b2b",
        font=dict(color="white"),
        legend=dict(bgcolor="#2b2b2b", bordercolor="gray", borderwidth=1),
        margin=dict(l=40, r=20, t=50, b=70),
        height=420,
    )
    return fig


# ==========================================
# SIDEBAR — CONTROL PANEL
# ==========================================
with st.sidebar:
    st.title("Control Panel")

    # 1. File Upload (PDFs or previously exported JSON)
    input_mode = st.radio(
        "Input Source",
        ["Upload OTDR PDFs", "Load Existing JSON"],
        horizontal=True,
    )

    if input_mode == "Upload OTDR PDFs":
        uploaded_pdfs = st.file_uploader(
            "1. Select PDF Files",
            type=["pdf"],
            accept_multiple_files=True,
        )
        process_clicked = st.button(
            "2. Start Processing",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_pdfs,
        )

        if process_clicked and uploaded_pdfs:
            total_files = len(uploaded_pdfs)
            progress_bar = st.progress(0)
            status_text = st.empty()
            add_log(f"Found {total_files} PDF File(s). Start Processing...")

            all_data = []
            # Camelot requires a real file path on disk; preserve original filenames in a temp dir
            with tempfile.TemporaryDirectory() as tmpdir:
                for idx, uploaded_file in enumerate(uploaded_pdfs, start=1):
                    status_text.text(f"Processing ({idx}/{total_files}): {uploaded_file.name}")
                    add_log(f"Processing ({idx}/{total_files}): {uploaded_file.name}")

                    temp_path = os.path.join(tmpdir, uploaded_file.name)
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    pdf_data = process_pdf(temp_path)
                    all_data.append(pdf_data)
                    progress_bar.progress(idx / total_files)

            st.session_state.all_data = all_data
            st.session_state.clustered_events = None
            st.session_state.event_summary = None
            status_text.empty()
            add_log(f"End Of Processing. Total Processed PDF Files: {len(all_data)}")
            st.success(f"Processed {len(all_data)} PDF file(s) successfully.")
    else:
        uploaded_json = st.file_uploader("Upload otdr_data.json", type=["json"])
        if uploaded_json is not None:
            if st.button("Load JSON Data", type="primary", use_container_width=True):
                try:
                    st.session_state.all_data = json.load(uploaded_json)
                    add_log(f"Loaded JSON: {uploaded_json.name} ({len(st.session_state.all_data)} files)")
                    st.success("JSON loaded successfully.")
                except Exception as e:
                    add_log(f"JSON Load Error: {e}")
                    st.error(f"Invalid JSON file: {e}")

    st.divider()

    # 2. Analysis Controls
    loss_threshold = st.number_input(
        "Loss Threshold (dB):",
        min_value=0.0,
        value=st.session_state.loss_threshold,
        step=0.05,
        format="%.2f",
    )

    analyze_clicked = st.button(
        "3. Analyze Events",
        use_container_width=True,
        disabled=len(st.session_state.all_data) == 0,
    )

    if analyze_clicked:
        st.session_state.loss_threshold = loss_threshold
        try:
            with st.spinner("Extracting & Analyzing Events..."):
                add_log("Extracting Events...")
                df_type = get_events(st.session_state.all_data)

                if df_type.empty:
                    add_log("Warning: No matching events found in uploaded files.")
                    st.warning("No matching Reflective / Non-Reflective / Positive events found.")
                else:
                    add_log("Analyzing Events...")
                    clustered, summary = analyze_events(
                        df_type,
                        loss_threshold=loss_threshold,
                        tolerance=0.3,
                        min_events=2,
                    )
                    st.session_state.clustered_events = clustered
                    st.session_state.event_summary = summary
                    add_log(
                        f"Analysis complete: {len(clustered)} events across {len(summary)} clusters."
                    )
                    st.success("Events Analyzed Successfully.")
        except Exception as e:
            add_log(f"Analyze Error: {e}")
            st.error(f"Analyze Error: {e}")

    st.divider()

    # 3. Distance Range Controls
    st.subheader("Plot Distance Range")
    min_dist = st.number_input(
        "Min Distance (km):",
        min_value=0.0,
        value=st.session_state.min_distance,
        step=1.0,
    )
    max_dist = st.number_input(
        "Max Distance (km):",
        min_value=0.1,
        value=st.session_state.max_distance,
        step=1.0,
    )
    if st.button(
        "Update Plots Distance",
        use_container_width=True,
        disabled=st.session_state.event_summary is None,
    ):
        if max_dist <= min_dist:
            st.error("Max Distance must be greater than Min Distance.")
        else:
            st.session_state.min_distance = min_dist
            st.session_state.max_distance = max_dist
            add_log(f"Updated plots range: {min_dist} km to {max_dist} km")

    # 4. Export JSON
    if st.session_state.all_data:
        json_bytes = json.dumps(
            st.session_state.all_data, ensure_ascii=False, indent=4
        ).encode("utf-8")
        st.download_button(
            label="Export JSON",
            data=json_bytes,
            file_name="otdr_data.json",
            mime="application/json",
            use_container_width=True,
        )

    st.divider()

    # 5. Activity Log Box
    st.caption("Activity Log")
    log_html = "<br>".join(st.session_state.logs[-50:])
    st.markdown(f'<div class="log-box">{log_html}</div>', unsafe_allow_html=True)

# ==========================================
# MAIN DASHBOARD AREA
# ==========================================
st.title("Fiber Events Analytics & Inspection Dashboard")

if st.session_state.clustered_events is None:
    st.info(
        "Upload your OTDR PDF reports (or an existing JSON file) in the sidebar, "
        "click **Start Processing**, and then **Analyze Events** to populate the dashboard."
    )
else:
    clustered_df = st.session_state.clustered_events
    summary_df = st.session_state.event_summary

    # KPI Summary Row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Processed Files", len(st.session_state.all_data))
    k2.metric("Total Events", len(clustered_df))
    k3.metric("Active Clusters (≥2 events)", len(summary_df))
    k4.metric(
        f"Events > {st.session_state.loss_threshold} dB",
        int(summary_df["loss_above_threshold"].sum()) if not summary_df.empty else 0,
    )

    st.divider()

    # --- Event Table & Filters ---
    st.subheader("Events Table & Filters")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        cluster_filter = st.text_input("Cluster ID", placeholder="All")
    with f2:
        min_pos_filter = st.text_input("Min Pos (km)", placeholder="0.0")
    with f3:
        max_pos_filter = st.text_input("Max Pos (km)", placeholder="Max")
    with f4:
        min_loss_filter = st.text_input("Min Loss (dB)", placeholder="0.1")

    filtered_df = clustered_df.copy()
    try:
        if cluster_filter.strip():
            filtered_df = filtered_df[filtered_df["cluster"] == int(cluster_filter.strip())]
        if min_pos_filter.strip() or max_pos_filter.strip():
            lo = float(min_pos_filter) if min_pos_filter.strip() else filtered_df["Pos./Length"].min()
            hi = float(max_pos_filter) if max_pos_filter.strip() else filtered_df["Pos./Length"].max()
            filtered_df = filtered_df[filtered_df["Pos./Length"].between(lo, hi)]
        if min_loss_filter.strip():
            filtered_df = filtered_df[filtered_df["Loss"] >= float(min_loss_filter.strip())]
    except ValueError:
        st.error("Please enter valid numeric values for filters.")

    display_df = filtered_df[["filename", "Pos./Length", "Loss", "cluster"]].rename(
        columns={
            "filename": "Filename",
            "Pos./Length": "Pos./Length (km)",
            "Loss": "Loss (dB)",
            "cluster": "Cluster",
        }
    )

    st.caption(f"Showing **{len(display_df)}** event(s)")
    st.dataframe(
        display_df.style.format({"Pos./Length (km)": "{:.4f}", "Loss (dB)": "{:.3f}"}),
        use_container_width=True,
        height=260,
        hide_index=True,
    )

    # Optional CSV export for filtered table
    st.download_button(
        label="Export Filtered Table (CSV)",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_otdr_events.csv",
        mime="text/csv",
    )

    st.divider()

    # --- Charts Section (Two Side-by-Side Interactive Plots) ---
    st.subheader("Analytics Charts")
    c1, c2 = st.columns(2)
    with c1:
        fig_loss = build_average_loss_chart(
            summary_df,
            st.session_state.min_distance,
            st.session_state.max_distance,
        )
        st.plotly_chart(fig_loss, use_container_width=True)

    with c2:
        fig_otdr = build_otdr_events_chart(
            summary_df,
            st.session_state.min_distance,
            st.session_state.max_distance,
        )
        st.plotly_chart(fig_otdr, use_container_width=True)