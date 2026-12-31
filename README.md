# Real-Time CV Object & Particle Size Analyzer

An interactive Computer Vision web application that segments separated and overlapping particles/objects from images or video streams, computes geometric dimensions in pixels and microns, plots live Particle Size Distribution (PSD) curves, and exports CSV reports.

## Features
- **Dual Segmentation Pipeline:** OpenCV Watershed (for overlapping microscopic particles) and pre-trained YOLOv8-seg (`ultralytics`) for general object segmentation.
- **Geometric Sizing:** Equivalent diameter, area, aspect ratio, and D50/D90 statistics with custom pixel-to-micron calibration.
- **Interactive Dashboard:** Built with Streamlit and Plotly for live overlays, PSD histograms + cumulative curves, and CSV report downloads.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py