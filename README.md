# Road Pothole Detection & Vision Intelligence System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-pothole-detection-app-app-qomnem.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: Production](https://img.shields.io/badge/Status-Production%20Live-brightgreen.svg)](https://sohailahmed-bsrh-pothole-detection-app-app-qomnem.streamlit.app/)

## Executive Overview
An autonomous computer vision system powered by a custom-trained YOLOv8 neural network for real-time pothole identification on municipal roadways.

🔗 **Live Public Application:** [https://sohailahmed-bsrh-pothole-detection-app-app-qomnem.streamlit.app/](https://sohailahmed-bsrh-pothole-detection-app-app-qomnem.streamlit.app/)

---

## Key Features & Analytics Capabilities
- **High-Precision**: High-Precision Image Detection with real-time bounding box annotations.
- **Full**: Full Video Stream Detection processing roadway video recordings.
- **Dynamic**: Dynamic Confidence Threshold slider for precision vs recall calibration.
- **Comprehensive**: Comprehensive Detection Summary reporting pothole counts and mean confidence.
- **Exportable**: Exportable detection results with processed imagery and tabular metrics.

---

## Dataset & Model Specifications

- **Dataset Description:** Curated road surface dataset comprising annotated road hazard imagery with bounding box coordinates for asphalt degradation.
- **Model Architecture & Methodology:** Ultralytics YOLOv8 custom-trained weights (`best.pt`, 5.95 MB), optimized for fast CPU/GPU inference latency with high mean Average Precision (mAP).
- **Interface & Framework:** Built with Python, Streamlit, Plotly Express, and Scikit-Learn / Ultralytics.

---

## Local Setup & Installation

To run this application locally on your workstation:

```bash
# 1. Clone repository
git clone https://github.com/sohailahmed-bsrh/pothole-detection-app.git
cd pothole-detection-app

# 2. Create and activate virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Streamlit application
streamlit run app.py
```

The application will launch in your browser at `http://localhost:8501`.

---

## Cloud Deployment

This repository is optimized for deployment on **Streamlit Community Cloud**:
- **Main file path:** `app.py`
- **Branch:** `main`
- **Python version:** 3.10+
- **Live Deployment URL:** [https://sohailahmed-bsrh-pothole-detection-app-app-qomnem.streamlit.app/](https://sohailahmed-bsrh-pothole-detection-app-app-qomnem.streamlit.app/)

---

## Author & Engineering Attribution

**Sohail Ahmed**  
AI & Data Science Engineer  
- **GitHub:** [@sohailahmed-bsrh](https://github.com/sohailahmed-bsrh)  
- **Portfolio:** [sohailahmed.devsil.com](https://sohailahmed.devsil.com)  
- **LinkedIn:** [sohail-ahmed-bsrh](https://linkedin.com/in/sohail-ahmed-bsrh)
