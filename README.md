# StressVision Dashboard

🚀 **Live Demo:** https://stressvision-single.onrender.com

A real-time computer vision dashboard for experimental stress-level analysis using facial cues and deep learning.

## Features

- Real-time webcam video analysis.
- YOLO-based detection of Face, Left Eye, Right Eye, and Mouth.
- CNN-based HIGH probability prediction.
- Session-level analysis using the 75th percentile (P75).
- LOW/HIGH session classification.
- Interactive Streamlit dashboard with probability trends.
- Flask backend for model inference.

## Tech Stack

- Python 3.11
- Streamlit
- Flask
- Streamlit WebRTC
- OpenCV
- TensorFlow / Keras
- Ultralytics YOLO
- NumPy and Pandas

## Project Structure

```text
StressVision_Dashboard/
├── app.py
├── backend.py
├── models/
│   ├── best.pt
│   └── custom_cnn_best.keras
├── README.md
└── .gitignore
```
