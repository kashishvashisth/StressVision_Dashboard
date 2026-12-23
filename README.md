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

## Datasets

The project includes two identified computer-vision dataset artifacts associated with its experimental models.

### Stress Classification (Custom CNN)

- Candidate source: MultiPENG. Folder and filename patterns match, but original provenance is not independently verified.
- Frame manifest records: 27,319.
- Unique participant-session combinations: 596.
- Labels: LOW and HIGH.
- The CNN processes full-frame images resized to 128 × 128 pixels.

### Facial Feature Detection (YOLO11n)

- Dataset: 11,992 annotated images.
- Classes: Face, Left Eye, Right Eye, Mouth.
- Training images: 8,931.
- Validation images: 1,533.
- Test images: 1,528.

### Dataset Relationship and Availability

The two dataset manifests share 596 participant-session combinations. Stress scores and LOW/HIGH labels match across all 596 combinations.

Original videos, extracted frames, and dataset archives are not included in this repository. The exact training data used for the currently deployed model weights and the dataset preparation history have not yet been independently verified.

Dataset source attribution and applicable redistribution terms must be verified before redistribution. Do not assume that the dataset or its recordings may be redistributed.
