import camelot
import json
import os
import matplotlib.pyplot as plt
import pandas as pd
from numpy import arange

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def to_float(value):
    """Convert Camelot cell value to float."""
    try:
        value = str(value).strip()
        if value in ["", "---", "-", "None"]:
            return None
        return float(value)
    except:
        return None

# ====================================================================================
def extract_event_table(table):
    """
    Convert Event Table from Camelot DataFrame
    into structured JSON data.
    """
    df = table.df
    events = []
    # Skip header rows
    for _, row in df.iloc[2:].iterrows():
        row = list(row)
        # Make sure row has enough columns
        while len(row) < 7:
            row.append("")
        event = {
            "type": str(row[0]).strip(),
            "no": to_float(row[1]),
            "position_length_km": to_float(row[2]),
            "loss_db": to_float(row[3]),
            "reflectance_db": to_float(row[4]),
            "attenuation_db_km": to_float(row[5]),
            "cumulative_db": to_float(row[6])
        }
        # Don't save completely empty rows
        if event["type"] or event["position_length_km"] is not None:
            events.append(event)
    return events

# ====================================================================================

def extract_test_parameters(table):
    """
    Convert Test Parameters table
    into structured JSON.
    """
    df = table.df
    parameters = {}
    for _, row in df.iterrows():
        row = list(row)
        if len(row) < 2:
            continue
        parameter = str(row[0]).strip()
        value = str(row[1]).strip()
        if not parameter:
            continue
        # Wavelength
        if "Wavelength" in parameter:
            try:
                parameters["wavelength_nm"] = float(
                    value.split()[0]
                )
            except:
                parameters["wavelength_nm"] = value
        # Range
        elif "Range" in parameter:
            parameters["range_km"] = to_float(value)
        # Pulse
        elif "Pulse" in parameter:
            parameters["pulse_us"] = to_float(value)
        # Duration
        elif "Duration" in parameter:
            parameters["duration_s"] = to_float(value)
    return parameters

# ====================================================================================
def Find_Extract(tables):
    event_table = None
    test_parameters_table = None
    # --------------------------------------
    # Find Event Table
    # --------------------------------------
    for table in tables:
        df = table.df
        text = " ".join(df.astype(str).values.flatten())
        if "Event Table" in text or ("First Connector" in text and "Non-Reflective" in text):
            event_table = table

        # ----------------------------------
        # Find Test Parameters
        # ----------------------------------
        if ("Wavelength" in text and "Range" in text and "Pulse" in text and "Duration" in text):
            test_parameters_table = table

    # --------------------------------------
    # Extract data
    # --------------------------------------
    event_data = []
    if event_table is not None:
        event_data = extract_event_table(event_table)

    test_parameters = {}
    if test_parameters_table is not None:
        test_parameters = extract_test_parameters( test_parameters_table)

    return event_data , test_parameters

# ====================================================================================
def process_pdf(pdf_path):
    filename = os.path.basename(pdf_path)
    try:
        tables = camelot.read_pdf(pdf_path, pages="all" )
        event_data ,test_parameters =  Find_Extract(tables)
        pdf_data = {
            "file": filename,
            "event_table": event_data,
            "test_parameters": test_parameters
        }

    except Exception as e:
        pdf_data = {
            "file": filename,
            "error": str(e),
            "event_table": [],
            "test_parameters": {}
        }

    finally:
        return pdf_data

# ====================================================================================
def load_json(JSON_file):
    with open(JSON_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

# ====================================================================================
def get_events(data):
    rows = []
    # Loop through all PDF files
    for pdf in data:
        filename = pdf["file"]
        # Loop through events
        for event in pdf.get("event_table", []):
            # Keep only Non-Reflective events & Positive
            if (event.get("type", "").strip().lower() == "reflective") or (event.get("type", "").strip().lower() == "non-reflective") or (event.get("type", "").strip().lower() =="positive"):
                rows.append({
                    "filename": filename,
                    "Pos./Length": event.get("position_length_km"),
                    "Loss": event.get("loss_db"),
                    "Reflectance": event.get("reflectance_db")
                })
    # Create DataFrame
    return pd.DataFrame(rows)

# ====================================================================================

def prepare_data(df):
    """
    Clean and convert position and loss columns to numeric.
    """
    df = df.copy()
    df["Pos./Length"] = pd.to_numeric(df["Pos./Length"],errors="coerce")
    df["Loss"] = pd.to_numeric(df["Loss"],errors="coerce")
    return df.dropna(subset=["Pos./Length"])

# ====================================================================================
# ====================================================================================
def cluster_events(df, tolerance=0.1):
    """
    Cluster events based on position.
    tolerance = 0.1 km = 100 meters
    Uses a fixed reference position for each cluster.
    """
    df = df.sort_values("Pos./Length").reset_index(drop=True)
    cluster_ids = []
    cluster_id = 0
    reference_position = None

    for position in df["Pos./Length"]:
        if reference_position is None:
            reference_position = position
        elif abs(position - reference_position) > tolerance:
            cluster_id += 1
            reference_position = position

        cluster_ids.append(cluster_id)

    df["cluster"] = cluster_ids
    return df
# ====================================================================================

def summarize_clusters(df, loss_threshold=0.2):
    """
    Create a summary for each position cluster.
    """
    summary = (
        df.groupby("cluster").agg(
            position_km=("Pos./Length", "mean"),
            min_position_km=("Pos./Length", "min"),
            max_position_km=("Pos./Length", "max"),
            # Loss statistics
            Average_Loss_dB=("Loss", "mean"),
            Maximum_Loss_dB=("Loss", "max"),

            number_of_events=("filename", "count"),
            number_of_files=("filename", "nunique"),
            loss_above_threshold=( "Loss",lambda x: (x > loss_threshold).sum()),
            missing_loss=("Loss", lambda x: x.isna().sum()),
            # Events matching your condition
            selected_events=("Loss", lambda x: ((x > loss_threshold) | (x.isna())).sum())
        ).reset_index().sort_values("position_km").reset_index(drop=True)
    )
    return summary

# ====================================================================================
def analyze_events(df, loss_threshold=0.2, tolerance=0.1, min_events=1):
    """
    Complete analysis pipeline.
    """
    # Clean data
    df = prepare_data(df)

    # Filter events
    #filtered_df = filter_events(df,loss_threshold)

    # Cluster positions
    clustered_df = cluster_events(df,tolerance)

    # Create summary
    summary = summarize_clusters( clustered_df, loss_threshold)

    # Remove small clusters
    summary = summary[ summary["number_of_events"] >= min_events].copy()

    return clustered_df, summary
# ====================================================================================

def filter_events(event_summary, x_ax  , y_ax  ,max_position=60,min_position = 0, min_loss=0):
    """
    Filter events by position and minimum number of fibers.
    """
    filtered_events = event_summary[
        (event_summary[x_ax] <= max_position) &
        (event_summary[y_ax] >= min_loss) &
        (event_summary[x_ax] >= min_position)
    ].copy()

    return filtered_events.sort_values("position_km")
# ====================================================================================

def add_event_labels(ax, events ,  x_ax , y_ax ):
    """
    Add position labels while alternating
    above and below the data points.
    """
    for i, (_, row) in enumerate(events.iterrows()):

        x = row[x_ax]
        y = row[y_ax]
        offset = (0, 12) if i % 2 == 0 else (0, -15)
        va = "bottom" if i % 2 == 0 else "top"

        ax.annotate(f"{x:.2f} km", xy=(x, y), xytext=offset,
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8,
            arrowprops={"arrowstyle": "-", "linewidth": 0.7, "color": "gray"}
        )

# ====================================================================================

def plot_event_chart(event_summary, ax=None, output_folder=None, filename="non_reflective_events.png",
                     max_position=60,min_position = 0, min_loss=0,dpi=300,log_callback=print,
                     x_ax = "position_km" , y_ax = "Average_Loss_dB" , ylabel = "Average Loss dB"
                    ):
    """
    Create and optionally save the event chart.
    """
    # Filter data
    filtered_events = filter_events(event_summary,max_position=max_position,min_position=min_position,
                                     min_loss=min_loss , x_ax=x_ax ,y_ax = y_ax )

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
        created_fig = True
    else:
        fig = ax.figure
        ax.clear()

    # White background
    fig.patch.set_facecolor("#2b2b2b")
    ax.set_facecolor("#1C1C1C")

    # Plot
    ax.plot(
        filtered_events[x_ax],
        filtered_events[y_ax],
        marker="o",
        color="#a3dbf3",
        linewidth=1.5,
        markersize=5
    )

    # Add labels
    add_event_labels( ax, filtered_events , x_ax=x_ax ,y_ax = y_ax)

    # Chart settings
    # ضبط العناوين والمحاور
    ax.set_xlabel("Position / Length (km)", color="white", fontsize=9)
    ax.set_ylabel(ylabel, color="white", fontsize=9)
    ax.set_title(f"Events Profile — {min_position} - {max_position} km", color="white", fontsize=11, weight="bold")
    ax.set_xlim(min_position, max_position)
    ax.grid(True, linestyle="--", alpha=0.2, color="gray")
    ax.tick_params(colors="gray", labelsize=8)

    fig.tight_layout()

    # Save chart
    if output_folder:
        clean_folder = output_folder.strip()
        os.makedirs(clean_folder, exist_ok=True)
        output_path = os.path.join(clean_folder, filename)
        output_path = os.path.normpath(output_path)

        if os.path.exists(output_path):
            try:
                os.remove(output_path)
                log_callback(f"Old Image Removed: {filename}")
            except OSError as e:
                log_callback(f"Can't Remove Old Image: {e}")


        fig.savefig(output_path, dpi=dpi, facecolor="#2b2b2b", bbox_inches="tight")
    

    if created_fig:
        plt.show()

    return filtered_events

# ====================================================================================
def plot_otdr_events(event_summary , output_folder,ax=None, max_position=60, min_position = 0,figsize=(12, 6), dpi=300 , 
                     filename = "otdr_chart.png",log_callback=print):
    
    df = event_summary[(event_summary["position_km"] < max_position)&(event_summary["position_km"] > min_position)].copy()
    df = df.sort_values("position_km").reset_index(drop=True)
    df["good"] = (df["number_of_events"] - df["loss_above_threshold"]- df["missing_loss"])

    # Prevent negative values
    df["good"] = df["good"].clip(lower=0)
    x = arange(len(df))

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        created_fig = True
    else:
        fig = ax.figure
        ax.clear()

    # تنسيق الألوان لتلائم Dark Mode الـ Dashboard
    ax.set_facecolor('#1C1C1C')
    fig.patch.set_facecolor('#2b2b2b') 

    ax.bar(x, df["good"], label="Good", color="#22c55e")
    ax.bar(x, df["missing_loss"], bottom=df["good"], label="Fiber Cut", color="#ef4444")
    ax.bar(x, df["loss_above_threshold"], bottom=(df["good"] + df["missing_loss"]),
           label="Loss Above Threshold", color="#f59e0b")
    
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p:.3f}" for p in df["position_km"]], rotation=90, ha="center", fontsize=7, color="gray")

    ax.set_xlabel("Position (km)", color="white", fontsize=9)
    ax.set_ylabel("Number of Events", color="white", fontsize=9)
    ax.set_title("OTDR Events by Position", color="white", fontsize=11, weight="bold")

    ax.tick_params(colors="gray", labelsize=8)
    ax.legend(facecolor='#2b2b2b', edgecolor='gray', labelcolor='white', fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.2, color="gray")

    fig.tight_layout()

    # حفظ الصورة إذا تم تمرير مجلد
    if output_folder:
        clean_folder = output_folder.strip()
        os.makedirs(clean_folder, exist_ok=True)
        output_path = os.path.join(clean_folder, filename)
        output_path = os.path.normpath(output_path)

        if os.path.exists(output_path):
            try:
                os.remove(output_path)
                log_callback(f"Old Image Removed: {filename}")
            except OSError as e:
                log_callback(f"Can't Remove Old Image: {e}")

        fig.savefig(output_path, dpi=dpi, facecolor="#2b2b2b", bbox_inches="tight")
    
    if created_fig:
        plt.show()