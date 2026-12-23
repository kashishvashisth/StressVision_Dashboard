
# StressVision Dashboard — Local Setup

## Requirements
- Python 3.11
- Node.js LTS and npm
- Git
- Webcam and modern browser

## 1. Clone Repository

```bash
git clone https://github.com/kashishvashisth/StressVision_Dashboard.git
cd StressVision_Dashboard
## 2. Backend Setup

Create and activate a Python virtual environment:

    python3.11 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    python -m pip install --upgrade pip
    pip install -r requirements-backend.txt

Windows activation:

    .venv\Scripts\Activate.ps1

## 3. Required Models

Make sure these files exist:

- models/best.onnx
- models/custom_cnn_best.keras

## 4. Start Backend

From the project root:

    python backend.py

Health check: http://127.0.0.1:5000/health

Keep this terminal running.

## 5. Frontend Setup

Open a second terminal:

    cd frontend
    npm install
    npm run dev

Open http://localhost:3000

Default local API URL: http://127.0.0.1:5000

Optional frontend/.env.local:

    NEXT_PUBLIC_API_URL=http://127.0.0.1:5000

Restart frontend after changing environment variables.

## 6. Camera Access

Allow camera permission in your browser. Deployed websites require HTTPS for webcam access.

## 7. Stop Application

Press Ctrl+C in both terminal windows.

## Troubleshooting

- Check backend status if API requests fail.
- Verify model files if model loading fails.
- Check API URL and camera permissions.
- Ensure Python 3.11 and Node.js LTS are installed.

## Disclaimer

This is an experimental research prototype, not a clinical diagnostic tool. Do not use its outputs for medical diagnosis or high-stakes decisions.
