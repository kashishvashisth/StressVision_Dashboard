# StressVision Dashboard

A computer-vision research prototype that analyzes webcam frames and provides an experimental visual-stress estimate.

## Current Technology Stack

- **Frontend:** Next.js, React, TypeScript
- **Backend:** Flask
- **Object Detection:** YOLO11n exported to ONNX Runtime
- **Image Classification:** Custom CNN using Keras

## Repository Structure

```text
StressVision_Dashboard/
├── backend.py
├── onnx_detector.py
├── models/
│   ├── best.onnx
│   └── custom_cnn_best.keras
├── frontend/
├── requirements-backend.txt
├── render.yaml
└── LOCAL_SETUP.md

## Run Locally

See [LOCAL_SETUP.md](LOCAL_SETUP.md) for complete instructions.

Quick steps:

1. Install Python 3.11 and Node.js LTS.
2. Install backend dependencies using `pip install -r requirements-backend.txt`.
3. Start the backend using `python backend.py`.
4. Open another terminal, enter `frontend/`, and run `npm install`.
5. Run `npm run dev` and open http://localhost:3000.

## Backend Endpoints

- `GET /health` — backend health check.
- `POST /predict` — processes an image and returns prediction results.

## Deployment

The frontend and backend are deployed separately. Configure `NEXT_PUBLIC_API_URL` in the frontend with the backend URL and `FRONTEND_ORIGIN` in the backend with the frontend origin.

## Disclaimer

This project is an experimental research prototype, not a clinical diagnostic tool. Its outputs should not be used for medical diagnosis or high-stakes decisions.
