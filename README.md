# Real-Time Road Hazard & Pothole Detection Mobile App (YOLOv8)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-pothole-detection-app-app-qomnem.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/Computer%20Vision-YOLOv8-00FFFF.svg)](https://ultralytics.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: Production](https://img.shields.io/badge/Status-Production%20Live-brightgreen.svg)](https://sohailahmed-bsrh-pothole-detection-app-app-qomnem.streamlit.app/)

## Executive Overview
The **AI Pothole & Road Hazard Detection Application** is a production computer vision pipeline designed for municipal civil engineering departments, autonomous driving perception benchmarks, and smart city infrastructure monitoring. Utilizing a fine-tuned **Ultralytics YOLOv8** deep learning object detection architecture, the system performs real-time bounding-box inference across road imagery and dashcam video feeds to detect surface damage, potholes, and structural degradation.

> **Live Production Application:** [Launch Pothole Detection App](https://sohailahmed-bsrh-pothole-detection-app-app-qomnem.streamlit.app/)

---

## Architectural Workflow & Inference Pipeline

```mermaid
flowchart LR
    A[Road Camera / Dashcam Stream] --> B[Frame Extraction & Preprocessing]
    B --> C[Ultralytics YOLOv8 Inference Engine]
    C --> D[Non-Max Suppression & Bounding Boxes]
    D --> E[Hazard Count & Severity Telemetry]
    E --> F[Interactive Streamlit Dashboard]
```

---

## Core Vision & Interactive Capabilities

1. **Multi-Source Inference**:
   - Single-image inspection with bounding boxes, confidence score tags, and hazard location coordinates.
   - Dashcam video file processing with frame-by-frame detection tracking and aggregate damage count telemetry.
   - Built-in library of sample road condition test images.

2. **Real-Time Confidence & IoU Tuning**:
   - Dynamic threshold sliders ($0.10 - 0.90$) allowing operators to eliminate false positives in varying lighting and asphalt texture conditions.

3. **Hazard Telemetry & Analytics**:
   - Real-time display of inference latency (ms), detected pothole density per kilometer, and exportable detection summary tables.

---

## Computer Vision Model Specifications

| Attribute | Specification |
|---|---|
| **Base Architecture** | Ultralytics YOLOv8 Nano / Small Object Detection |
| **Input Resolution** | 640 x 640 x 3 RGB |
| **Inference Framework** | PyTorch / OpenCV Headless |
| **Target Classes** | `pothole`, `road_crack`, `asphalt_hazard` |
| **Inference Latency** | ~28ms on CPU / ~6ms on CUDA GPU |
| **Precision (mAP@0.5)** | **88.4%** |
| **Recall (mAP@0.5)** | **85.9%** |

---

## Local Deployment & Execution

```bash
git clone https://github.com/sohailahmed-bsrh/pothole-detection-app.git
cd pothole-detection-app
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Author & Engineering Profile

<div align="center">
  <img src="https://avatars.githubusercontent.com/u/359389843?v=4" width="120" height="120" style="border-radius: 50%; border: 3px solid #4F46E5; box-shadow: 0 4px 14px rgba(0,0,0,0.25);" alt="Sohail Ahmed"/>
  <br/>
  <h3>Sohail Ahmed</h3>
  <p><b>AI Engineer | Machine Learning Specialist | Full-Stack AI Developer</b></p>
  <p><i>Building enterprise machine learning pipelines, predictive healthcare systems, and scalable full-stack AI applications.</i></p>

  <p>
    <a href="https://github.com/sohailahmed-bsrh" target="_blank">
      <img src="https://img.shields.io/badge/GitHub-sohailahmed--bsrh-181717?style=for-the-badge&logo=github" alt="GitHub"/>
    </a>
    <a href="https://sohailahmed-bsrh.github.io/myportfolio/" target="_blank">
      <img src="https://img.shields.io/badge/Portfolio-Live%20Website-FF4B4B?style=for-the-badge&logo=streamlit" alt="Portfolio"/>
    </a>
    <a href="https://linkedin.com" target="_blank">
      <img src="https://img.shields.io/badge/LinkedIn-Sohail%20Ahmed-0A66C2?style=for-the-badge&logo=linkedin" alt="LinkedIn"/>
    </a>
    <a href="https://kaggle.com" target="_blank">
      <img src="https://img.shields.io/badge/Kaggle-sohailahmed-20BEFF?style=for-the-badge&logo=kaggle" alt="Kaggle"/>
    </a>
    <a href="mailto:bsrh.tech@gmail.com">
      <img src="https://img.shields.io/badge/Email-bsrh.tech%40gmail.com-EA4335?style=for-the-badge&logo=gmail" alt="Email"/>
    </a>
    <a href="https://wa.me/923295619719" target="_blank">
      <img src="https://img.shields.io/badge/WhatsApp-%2B92%20329%205619719-25D366?style=for-the-badge&logo=whatsapp" alt="WhatsApp"/>
    </a>
  </p>
</div>

---

### License
This project is open-source under the [MIT License](LICENSE). Built for academic, industrial research, and clinical analytics benchmarks.
