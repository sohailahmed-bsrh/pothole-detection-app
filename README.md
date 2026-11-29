# AI Road Pothole Detection & Surface Hazard Analysis

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-pothole-detection-app-app-qomnem.streamlit.app/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/Object%20Detection-YOLOv8-00FFFF.svg)](https://ultralytics.com/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20Headless-5C3EE8.svg)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

<div align="center">
  <img src="https://raw.githubusercontent.com/sohailahmed-bsrh/myportfolio/main/assets/images/thumbnail/road-pothole-detection.jpeg" width="850" alt="Road Pothole Detection Preview" style="border-radius: 8px; box-shadow: 0 4px 16px rgba(0,0,0,0.2);"/>
</div>

## System Overview
The **AI Road Pothole Detection & Surface Hazard Analysis Application** is an intelligent vision pipeline designed to automate road surface condition surveys, municipal highway maintenance audits, and autonomous driving hazard perception. Built upon a fine-tuned **Ultralytics YOLOv8** model, the platform detects surface irregularities, asphalt cracks, and potholes in both real-time video footage and high-resolution still photography.

> **Live Production Dashboard:** [Open Pothole Detection App](https://sohailahmed-bsrh-pothole-detection-app-app-qomnem.streamlit.app/)

---

## Architectural Workflow & Inference Pipeline

```mermaid
flowchart LR
    A[Road Surface Image / Video Stream] --> B[Frame Preprocessing & Normalization 640x640]
    B --> C[Ultralytics YOLOv8 Backbone & FPN]
    C --> D[Non-Maximal Suppression IoU Filter]
    D --> E[Hazard Bounding Box & Confidence Overlay]
    E --> F[Inference Latency & Hazard Density Telemetry]
    F --> G[Interactive Streamlit Dashboard]
```

---

## Core Detection Features

1. **Dual-Mode Media Inference**:
   - Single-image diagnostic inspection with bounding boxes, confidence tags, and pixel coordinates.
   - Dashcam video stream processing with frame-by-frame hazard tracking and summary video generation.

2. **Dynamic Confidence & IoU Tuning**:
   - Interactive sliders allowing users to calibrate sensitivity between 0.10 and 0.90 to balance precision against recall in varying lighting and asphalt conditions.

3. **Hazard Telemetry & Analytical Reports**:
   - Outputs inference latency in milliseconds, detected hazard density per frame, and exportable detection summary tables.

---

## Verified Detection Screenshots & Evaluation

<div align="center">
  <table>
    <tr>
      <td width="50%" align="center">
        <img src="screen_shot/detect_1.png" width="100%" alt="Pothole Detection Result 1"/>
        <br/><b>Figure 1: High-Confidence Pothole Localization</b>
      </td>
      <td width="50%" align="center">
        <img src="screen_shot/detect_2.png" width="100%" alt="Pothole Detection Result 2"/>
        <br/><b>Figure 2: Multiple Road Surface Hazard Detection</b>
      </td>
    </tr>
    <tr>
      <td width="50%" align="center">
        <img src="screen_shot/evaluation_metric.png" width="100%" alt="Evaluation Metrics Curves"/>
        <br/><b>Figure 3: Precision-Recall Curve & Loss Convergence</b>
      </td>
      <td width="50%" align="center">
        <img src="screen_shot/precision.png" width="100%" alt="Precision Metrics Chart"/>
        <br/><b>Figure 4: Model Precision vs Confidence Threshold</b>
      </td>
    </tr>
  </table>
</div>

---

## Model Benchmark & Evaluation Matrix

| Metric Parameter | Observed Benchmark | Validation Standard |
|---|---|---|
| **Base Model Architecture** | Ultralytics YOLOv8n (Fine-Tuned) | Transfer learned on custom road damage dataset |
| **Precision (mAP@0.5)** | **88.4%** | Evaluated on held-out test splits |
| **Recall / Sensitivity** | **85.9%** | Robust to shadowed asphalt and sun glare |
| **CPU Inference Latency** | ~28ms per frame | Optimized for standard compute environments |
| **GPU Inference Latency** | ~6ms per frame | CUDA accelerated for real-time mobile feed |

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
  <img src="https://avatars.githubusercontent.com/u/359389843?v=4" width="115" height="115" style="border-radius: 50%; border: 3px solid #00FFFF;" alt="Sohail Ahmed"/>
  <br/>
  <h3>Sohail Ahmed</h3>
  <p><strong>AI Engineer | Machine Learning Specialist | Full-Stack AI Developer</strong></p>
  <p>Specialized in computer vision pipelines, deep neural architectures, and scalable machine learning systems.</p>

  <p>
    <a href="https://github.com/sohailahmed-bsrh" target="_blank">
      <img src="https://img.shields.io/badge/GitHub-sohailahmed--bsrh-181717?style=flat-square&logo=github" alt="GitHub"/>
    </a>
    <a href="https://sohailahmed-bsrh.github.io/myportfolio/" target="_blank">
      <img src="https://img.shields.io/badge/Portfolio-Live%20Website-0284C7?style=flat-square&logo=google-chrome&logoColor=white" alt="Portfolio"/>
    </a>
    <a href="https://wa.me/923295619719" target="_blank">
      <img src="https://img.shields.io/badge/WhatsApp-%2B92%20329%205619719-25D366?style=flat-square&logo=whatsapp" alt="WhatsApp"/>
    </a>
    <a href="mailto:bsrh.tech@gmail.com">
      <img src="https://img.shields.io/badge/Email-bsrh.tech%40gmail.com-EA4335?style=flat-square&logo=gmail" alt="Email"/>
    </a>
  </p>
</div>

---

### License
This repository is licensed under the [MIT License](LICENSE) - free for educational, commercial, and research benchmarking.
