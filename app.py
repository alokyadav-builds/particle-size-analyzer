import os
import tempfile
import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
import streamlit as st

from cv_pipeline import (
    generate_sample_particles,
    load_yolo_model,
    segment_watershed,
    segment_yolov8,
)

st.set_page_config(page_title="Real-Time CV Particle Size Analyzer", layout="wide")


@st.cache_resource
def get_yolo():
    return load_yolo_model("yolov8n-seg.pt")


def build_psd_figure(df: pd.DataFrame) -> go.Figure:
    """Builds a Particle Size Distribution (PSD) histogram + cumulative curve."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    diameters = df["Eq. Diameter (µm)"].dropna().values

    if len(diameters) == 0:
        return fig

    sorted_d = np.sort(diameters)
    cum_pct = np.arange(1, len(sorted_d) + 1) / len(sorted_d) * 100.0

    fig.add_trace(
        go.Histogram(
            x=diameters,
            nbinsx=min(20, max(5, len(diameters) // 2)),
            name="Count (Histogram)",
            marker_color="#3B82F6",
            opacity=0.75,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=sorted_d,
            y=cum_pct,
            mode="lines+markers",
            name="Cumulative %",
            line=dict(color="#EF4444", width=2.5),
            marker=dict(size=5),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title="Particle Size Distribution (PSD) & Cumulative Curve",
        xaxis_title="Equivalent Diameter (µm)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=50, b=20),
        height=400,
    )
    fig.update_yaxes(title_text="Particle Count", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative Undersize (%)", range=[0, 105], secondary_y=True)
    return fig


def render_results(orig_rgb: np.ndarray, overlay_rgb: np.ndarray, df: pd.DataFrame):
    """Displays KPIs, visual overlay, PSD chart, data table, and CSV export."""
    if df.empty:
        st.warning("No objects detected. Try toggling 'Invert Image' or adjusting sensitivity in the sidebar.")
        st.image(orig_rgb, caption="Original Input")
        return

    diameters = df["Eq. Diameter (µm)"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Detected", len(df))
    c2.metric("Mean Diameter", f"{diameters.mean():.2f} µm")
    c3.metric("D50 (Median)", f"{np.percentile(diameters, 50):.2f} µm")
    c4.metric("D90 (90th %ile)", f"{np.percentile(diameters, 90):.2f} µm")

    col_a, col_b = st.columns(2)
    col_a.image(orig_rgb, caption="Original Image")
    col_b.image(overlay_rgb, caption="Segmented Overlay")

    st.plotly_chart(build_psd_figure(df))

    st.subheader("Per-Object Measurement Table")
    st.dataframe(df)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download CSV Report",
        data=csv_bytes,
        file_name="particle_size_report.csv",
        mime="text/csv",
    )


# --- UI Header & Sidebar ---
st.title("Real-Time CV Object & Particle Size Analyzer")
st.caption("Automated instance segmentation, pixel-to-micron sizing, and live Particle Size Distribution (PSD) analytics.")

with st.sidebar:
    st.header("Configuration")
    input_mode = st.radio("Input Source", ["Built-in Sample", "Upload Image", "Upload Video"])
    engine = st.selectbox("Segmentation Engine", ["OpenCV Watershed (Particles)", "YOLOv8-seg (General Objects)"])
    um_per_px = st.number_input("Calibration Scale (µm per pixel)", min_value=0.01, max_value=1000.0, value=1.5, step=0.1)

    st.divider()
    if engine.startswith("OpenCV"):
        invert_img = st.checkbox("Invert Image (Dark particles on light bg)", value=True)
        dist_thresh = st.slider("Overlap Separation Sensitivity", 0.10, 0.70, 0.35, 0.05)
        min_area = st.slider("Min Particle Area (px²)", 10, 500, 40, 10)
    else:
        conf_thresh = st.slider("YOLOv8 Confidence Threshold", 0.10, 0.90, 0.25, 0.05)


def run_engine(frame_rgb: np.ndarray):
    if engine.startswith("OpenCV"):
        return segment_watershed(frame_rgb, um_per_px, invert_img, dist_thresh, min_area)
    model = get_yolo()
    return segment_yolov8(frame_rgb, model, um_per_px, conf_thresh)


# --- Main Execution ---
if input_mode == "Built-in Sample":
    sample_img = generate_sample_particles()
    overlay, df = run_engine(sample_img)
    render_results(sample_img, overlay, df)

elif input_mode == "Upload Image":
    uploaded = st.file_uploader("Upload a microscope or object image", type=["png", "jpg", "jpeg", "bmp", "tif"])
    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        img_rgb = np.array(pil_img)
        overlay, df = run_engine(img_rgb)
        render_results(img_rgb, overlay, df)
    else:
        st.info("Upload an image above, or select 'Built-in Sample' in the sidebar to test immediately.")

elif input_mode == "Upload Video":
    vid_file = st.file_uploader("Upload a video stream (.mp4, .mov, .avi)", type=["mp4", "mov", "avi"])
    frame_skip = st.sidebar.slider("Process every Nth frame", 1, 15, 5)
    max_frames = st.sidebar.slider("Max frames to analyze", 10, 200, 50, 10)

    if vid_file is not None and st.button("Start Real-Time Analysis"):
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(vid_file.read())
        tfile.close()

        cap = cv2.VideoCapture(tfile.name)
        frame_slot = st.empty()
        kpi_slot = st.empty()
        chart_slot = st.empty()

        all_frames_data = []
        frame_idx = 0
        processed = 0

        while cap.isOpened() and processed < max_frames:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if frame_idx % frame_skip == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                overlay, df = run_engine(frame_rgb)
                frame_slot.image(overlay, caption=f"Live Frame #{frame_idx} | Detected: {len(df)}")

                if not df.empty:
                    df["Frame"] = frame_idx
                    all_frames_data.append(df)
                    kpi_slot.markdown(
                        f"**Frame {frame_idx}** — Count: `{len(df)}` | "
                        f"Mean Diameter: `{df['Eq. Diameter (µm)'].mean():.2f} µm`"
                    )
                    chart_slot.plotly_chart(build_psd_figure(df), key=f"vid_psd_{frame_idx}")
                processed += 1
            frame_idx += 1

        cap.release()
        os.remove(tfile.name)

        if all_frames_data:
            combined_df = pd.concat(all_frames_data, ignore_index=True)
            st.success(f"Finished processing {processed} frames.")
            st.download_button(
                "Download Full Video CSV Report",
                combined_df.to_csv(index=False).encode("utf-8"),
                file_name="video_particle_report.csv",
                mime="text/csv",
            )