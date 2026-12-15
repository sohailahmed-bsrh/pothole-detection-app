import os
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(
    page_title="Road Pothole Detection | YOLOv8",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------
# CUSTOM CSS & TYPOGRAPHY
# ----------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

[data-testid="stAppViewContainer"] {
    background-color: #F8FAFC;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
}

.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%);
    padding: 2rem 2.25rem;
    border-radius: 16px;
    color: #FFFFFF;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.08);
}

.hero-badge {
    display: inline-block;
    background: rgba(56, 189, 248, 0.16);
    color: #7DD3FC;
    border: 1px solid rgba(125, 211, 252, 0.35);
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.75rem;
}

.hero-title {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 0 0 0.4rem 0;
    color: #FFFFFF;
    line-height: 1.2;
}

.hero-subtitle {
    font-size: 0.98rem;
    color: #CBD5E1;
    margin: 0;
    font-weight: 400;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}

.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.35rem;
}

.kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
}

.kpi-sub {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 0.25rem;
}

.section-heading {
    font-size: 1.1rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0.5rem 0 0.75rem 0;
    letter-spacing: -0.01em;
}

.empty-state {
    background: #FFFFFF;
    border: 1.5px dashed #CBD5E1;
    border-radius: 14px;
    padding: 2.5rem 1.5rem;
    text-align: center;
    color: #475569;
    margin-top: 0.75rem;
}

.sidebar-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
    font-size: 0.86rem;
    color: #334155;
}

.app-footer {
    text-align: center;
    color: #64748B;
    font-size: 0.85rem;
    padding: 1.5rem 0 0.5rem 0;
    border-top: 1px solid #E2E8F0;
    margin-top: 2.5rem;
}
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------
# MODEL LOADER
# ----------------------------
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "best.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights not found at {model_path}")
    return YOLO(model_path)


try:
    model = load_model()
except Exception as exc:
    st.error(f"Failed to load YOLOv8 model: {exc}")
    st.stop()


# ----------------------------
# HELPERS
# ----------------------------
def render_kpi(label: str, value: str, sub: str = "") -> None:
    sub_html = f"<div class='kpi-sub'>{sub}</div>" if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def classify_severity(area_pct: float) -> str:
    if area_pct >= 5.0:
        return "High"
    if area_pct >= 1.5:
        return "Medium"
    return "Low"


def run_image_inference(pil_image: Image.Image, conf: float, iou: float):
    """Run YOLOv8 inference on a PIL image and return annotated RGB image, boxes, and latency."""
    start = time.perf_counter()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        pil_image.save(tmp.name)
        tmp_path = tmp.name

    try:
        results = model.predict(tmp_path, conf=conf, iou=iou, verbose=False)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    result = results[0]
    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    latency = time.perf_counter() - start
    return annotated_rgb, result.boxes, latency


def render_detection_results(pil_image: Image.Image, annotated_rgb: np.ndarray, boxes, latency: float):
    img_w, img_h = pil_image.size
    img_area = max(img_w * img_h, 1)
    pothole_count = len(boxes)

    avg_conf = (
        float(np.mean(boxes.conf.cpu().numpy()) * 100) if pothole_count > 0 else 0.0
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("<div class='section-heading'>Original Road Image</div>", unsafe_allow_html=True)
        st.image(pil_image, use_container_width=True)
    with c2:
        st.markdown("<div class='section-heading'>YOLOv8 Detection Output</div>", unsafe_allow_html=True)
        st.image(annotated_rgb, use_container_width=True)

    st.write("")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Potholes Detected", str(pothole_count), "Bounding boxes above threshold")
    with k2:
        render_kpi("Avg Confidence", f"{avg_conf:.1f}%", "Mean detection score")
    with k3:
        render_kpi("Inference Latency", f"{latency:.2f}s", f"Resolution {img_w}x{img_h}")
    with k4:
        render_kpi("Model", "YOLOv8", "Ultralytics Custom Weights")

    st.write("")
    st.markdown("<div class='section-heading'>Detection Breakdown</div>", unsafe_allow_html=True)

    if pothole_count > 0:
        rows = []
        for idx, box in enumerate(boxes):
            conf_pct = float(box.conf[0]) * 100
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            area_pct = ((x2 - x1) * (y2 - y1) / img_area) * 100
            rows.append(
                {
                    "ID": idx + 1,
                    "Class": "Pothole",
                    "Confidence": f"{conf_pct:.2f}%",
                    "Severity": classify_severity(area_pct),
                    "Frame Coverage": f"{area_pct:.2f}%",
                    "Bounding Box (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No potholes detected at the current confidence threshold. Try lowering the confidence slider in the sidebar.")

    result_pil = Image.fromarray(annotated_rgb)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as out_tmp:
        result_pil.save(out_tmp.name)
        out_path = out_tmp.name

    try:
        with open(out_path, "rb") as f:
            st.download_button(
                "Download Annotated Image",
                data=f.read(),
                file_name="detected_potholes.png",
                mime="image/png",
                use_container_width=True,
            )
    finally:
        if os.path.exists(out_path):
            os.unlink(out_path)


# ----------------------------
# SIDEBAR
# ----------------------------
with st.sidebar:
    st.markdown("### Inspection Controls")
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.45,
        step=0.05,
        help="Minimum confidence required to display a pothole detection.",
    )
    iou_threshold = st.slider(
        "IoU Threshold (NMS)",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="Intersection-over-Union threshold for Non-Maximum Suppression.",
    )

    st.markdown("---")
    st.markdown("### System Profile")
    st.markdown(
        """
        <div class="sidebar-card">
            <strong>Architecture:</strong> YOLOv8 (best.pt)<br>
            <strong>Framework:</strong> Ultralytics &amp; OpenCV<br>
            <strong>Task:</strong> Road Surface Anomaly Detection
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="sidebar-card">
            <strong>Engineered by:</strong> Sohail Ahmed<br>
            <a href="https://sohail.devsil.com" target="_blank" style="color:#2563EB;text-decoration:none;">sohail.devsil.com</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------
# HERO HEADER
# ----------------------------
st.markdown(
    """
<div class="hero-banner">
    <div class="hero-badge">Computer Vision &bull; YOLOv8 Inference</div>
    <h1 class="hero-title">AI Road Pothole Detection System</h1>
    <p class="hero-subtitle">
        Automated road surface inspection for potholes using custom-trained YOLOv8 object detection across images, video streams, and camera snapshots.
    </p>
</div>
""",
    unsafe_allow_html=True,
)

# ----------------------------
# MAIN TABS
# ----------------------------
tab_image, tab_video, tab_camera = st.tabs(
    ["Image Inspection", "Video Inspection", "Camera Snapshot"]
)

with tab_image:
    uploaded_file = st.file_uploader(
        "Upload a road surface image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        key="image_uploader",
    )
    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file).convert("RGB")
        with st.spinner("Running YOLOv8 road inspection..."):
            annotated_rgb, boxes, latency = run_image_inference(
                pil_img, conf_threshold, iou_threshold
            )
        render_detection_results(pil_img, annotated_rgb, boxes, latency)
    else:
        st.markdown(
            """
            <div class="empty-state">
                <strong>No image uploaded yet</strong><br>
                Upload a road photograph above to detect potholes, inspect confidence scores, and export annotated results.
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_video:
    video_file = st.file_uploader(
        "Upload a road inspection video (MP4, AVI, MOV)",
        type=["mp4", "avi", "mov"],
        key="video_uploader",
    )
    if video_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as in_tmp:
            in_tmp.write(video_file.read())
            in_video_path = in_tmp.name

        out_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        out_video_path = out_tmp.name
        out_tmp.close()

        cap = cv2.VideoCapture(in_video_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

        writer = cv2.VideoWriter(
            out_video_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        progress_bar = st.progress(0, text="Processing video frames...")
        frame_preview = st.empty()
        total_detections = 0
        processed_frames = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                results = model.predict(
                    frame, conf=conf_threshold, iou=iou_threshold, verbose=False
                )
                total_detections += len(results[0].boxes)
                annotated_frame = results[0].plot()
                writer.write(annotated_frame)

                processed_frames += 1
                if processed_frames % 5 == 0 or processed_frames == total_frames:
                    rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    frame_preview.image(rgb_frame, channels="RGB", use_container_width=True)
                    pct = min(processed_frames / total_frames, 1.0)
                    progress_bar.progress(
                        pct,
                        text=f"Processed {processed_frames}/{total_frames} frames ({total_detections} detections)",
                    )
        finally:
            cap.release()
            writer.release()
            if os.path.exists(in_video_path):
                os.unlink(in_video_path)

        progress_bar.progress(1.0, text=f"Completed {processed_frames} frames.")
        st.success(
            f"Video inspection finished: {total_detections} total pothole detections across {processed_frames} frames."
        )

        with open(out_video_path, "rb") as f:
            st.download_button(
                "Download Annotated Video (MP4)",
                data=f.read(),
                file_name="detected_potholes.mp4",
                mime="video/mp4",
                use_container_width=True,
            )
        if os.path.exists(out_video_path):
            os.unlink(out_video_path)
    else:
        st.markdown(
            """
            <div class="empty-state">
                <strong>No video uploaded yet</strong><br>
                Upload a dashcam or road survey video to run frame-by-frame YOLOv8 detection and export the annotated MP4.
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_camera:
    st.caption("Capture a road snapshot directly from your browser camera for instant pothole inspection.")
    cam_image = st.camera_input("Capture Road Surface")
    if cam_image is not None:
        pil_cam = Image.open(cam_image).convert("RGB")
        with st.spinner("Analyzing captured frame..."):
            annotated_rgb, boxes, latency = run_image_inference(
                pil_cam, conf_threshold, iou_threshold
            )
        render_detection_results(pil_cam, annotated_rgb, boxes, latency)

# ----------------------------
# FOOTER
# ----------------------------
st.markdown(
    """
<div class="app-footer">
    <strong>AI Road Pothole Detection System</strong> &bull; Powered by YOLOv8 &amp; Streamlit &bull; Engineered by <strong>Sohail Ahmed</strong>
</div>
""",
    unsafe_allow_html=True,
)
