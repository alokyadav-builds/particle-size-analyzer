import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


def load_yolo_model(model_name: str = "yolov8n-seg.pt") -> YOLO:
    """Loads the pre-trained YOLOv8 instance segmentation model."""
    return YOLO(model_name)


def generate_sample_particles(width: int = 640, height: int = 480) -> np.ndarray:
    """Generates a synthetic microscope image with overlapping particles for instant testing."""
    rng = np.random.default_rng(42)
    img = np.full((height, width, 3), 235, dtype=np.uint8)

    # Draw 35 particles of varying sizes, including intentional overlaps
    for _ in range(35):
        cx = int(rng.integers(50, width - 50))
        cy = int(rng.integers(50, height - 50))
        rx = int(rng.integers(12, 36))
        ry = int(rx * rng.uniform(0.75, 1.25))
        angle = int(rng.integers(0, 180))
        shade = int(rng.integers(55, 115))
        cv2.ellipse(img, (cx, cy), (rx, ry), angle, 0, 360, (shade, shade, shade + 10), -1)

    # Add realistic microscope sensor noise + slight blur
    noise = rng.normal(0, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def _compute_metrics(area_px: float, w: float, h: float, um_per_px: float) -> dict:
    """Converts pixel geometry into micron measurements."""
    eq_diam_px = float(np.sqrt(4.0 * area_px / np.pi))
    eq_diam_um = eq_diam_px * um_per_px
    area_um2 = area_px * (um_per_px ** 2)
    aspect_ratio = float(max(w, h) / max(min(w, h), 1e-5))
    return {
        "Area (px²)": round(area_px, 2),
        "Area (µm²)": round(area_um2, 2),
        "Eq. Diameter (px)": round(eq_diam_px, 2),
        "Eq. Diameter (µm)": round(eq_diam_um, 2),
        "Aspect Ratio": round(aspect_ratio, 2),
    }


def segment_watershed(
    image_rgb: np.ndarray,
    um_per_px: float = 1.0,
    invert: bool = True,
    dist_thresh: float = 0.35,
    min_area: int = 40,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Segments separated and overlapping particles using OpenCV Watershed."""
    overlay = image_rgb.copy()
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh_mode = cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU if invert else cv2.THRESH_BINARY + cv2.THRESH_OTSU
    _, binary = cv2.threshold(blurred, 0, 255, thresh_mode)

    # Remove small noise and separate touching objects
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    max_dist = float(dist_transform.max())
    if max_dist == 0:
        return overlay, pd.DataFrame()

    _, sure_fg = cv2.threshold(dist_transform, dist_thresh * max_dist, 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image_rgb.copy(), markers)

    records = []
    obj_id = 1
    rng = np.random.default_rng(123)

    for label in range(2, num_labels + 1):
        obj_mask = (markers == label).astype(np.uint8)
        area_px = float(np.count_nonzero(obj_mask))
        if area_px < min_area:
            continue

        contours, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)

        color = tuple(int(c) for c in rng.integers(40, 230, size=3))
        # Semi-transparent fill + crisp contour + ID label
        colored_mask = np.zeros_like(overlay)
        colored_mask[obj_mask == 1] = color
        overlay = cv2.addWeighted(overlay, 1.0, colored_mask, 0.35, 0)
        cv2.drawContours(overlay, [cnt], -1, color, 2)
        cv2.putText(
            overlay,
            str(obj_id),
            (x, max(y - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            overlay,
            str(obj_id),
            (x, max(y - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (20, 20, 20),
            1,
        )

        metrics = _compute_metrics(area_px, w, h, um_per_px)
        records.append({"ID": obj_id, "Class": "particle", **metrics})
        obj_id += 1

    return overlay, pd.DataFrame(records)


def segment_yolov8(
    image_rgb: np.ndarray,
    model: YOLO,
    um_per_px: float = 1.0,
    conf_thresh: float = 0.25,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Segments objects using pre-trained YOLOv8-seg instance segmentation."""
    overlay = image_rgb.copy()
    orig_h, orig_w = image_rgb.shape[:2]

    # Ultralytics expects BGR numpy arrays
    results = model.predict(image_rgb[:, :, ::-1], conf=conf_thresh, verbose=False)
    res = results[0]

    if res.masks is None or res.boxes is None:
        return overlay, pd.DataFrame()

    masks_data = res.masks.data.cpu().numpy()
    boxes = res.boxes
    records = []
    rng = np.random.default_rng(7)

    for idx, raw_mask in enumerate(masks_data):
        resized_mask = cv2.resize(raw_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        binary_mask = (resized_mask > 0.5).astype(np.uint8)
        area_px = float(np.count_nonzero(binary_mask))
        if area_px <= 0:
            continue

        x1, y1, x2, y2 = boxes.xyxy[idx].cpu().numpy()
        cls_id = int(boxes.cls[idx].item())
        cls_name = model.names.get(cls_id, str(cls_id))
        conf = float(boxes.conf[idx].item())

        color = tuple(int(c) for c in rng.integers(50, 240, size=3))
        colored_mask = np.zeros_like(overlay)
        colored_mask[binary_mask == 1] = color
        overlay = cv2.addWeighted(overlay, 1.0, colored_mask, 0.4, 0)

        cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        tag = f"#{idx + 1} {cls_name} ({conf:.2f})"
        cv2.putText(overlay, tag, (int(x1), max(int(y1) - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        metrics = _compute_metrics(area_px, x2 - x1, y2 - y1, um_per_px)
        records.append({"ID": idx + 1, "Class": cls_name, "Confidence": round(conf, 2), **metrics})

    return overlay, pd.DataFrame(records)