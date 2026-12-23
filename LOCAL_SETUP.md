# StressVision Dashboard — Local Setup Guide

Follow these steps in order to run the project on your local machine.

## Requirements

Before starting, install:
- Python 3.11
- Node.js LTS and npm
- Git
- A modern web browser
- Webcam

## STEP 1 — Clone the GitHub Repository

Open Terminal and run:

    git clone https://github.com/kashishvashisth/StressVision_Dashboard.git

Go inside the project folder:

    cd StressVision_Dashboard

## STEP 2 — Create a Python Virtual Environment

Make sure you are inside the project root directory.

Create the virtual environment:

    python3.11 -m venv .venv

Activate it on macOS/Linux:

    source .venv/bin/activate

For Windows PowerShell:

    .venv\Scripts\Activate.ps1

## STEP 3 — Install Backend Dependencies

Make sure the virtual environment is activated.

Upgrade pip:

    python -m pip install --upgrade pip

Install all backend dependencies:

    pip install -r requirements-backend.txt

Wait until the installation is complete.

## STEP 4 — Verify Required Model Files

Make sure the following model files are present:

- models/best.onnx
- models/custom_cnn_best.keras

These files are required by the backend for detection and classification.

## STEP 5 — Start the Flask Backend

Open Terminal in the project root directory.

Activate the virtual environment if it is not already active:

    source .venv/bin/activate

Start the backend:

    python backend.py

The backend runs at:

    http://127.0.0.1:5000

Check the backend health endpoint in your browser:

    http://127.0.0.1:5000/health

Keep this terminal window open while using the application.

## STEP 6 — Open a Second Terminal for the Frontend

Do not stop the backend.

Open a new Terminal window and navigate to the project:

    cd StressVision_Dashboard/frontend

If you are already in the project root, simply run:

    cd frontend

Install frontend dependencies:

    npm install

## STEP 7 — Start the Next.js Frontend

In the frontend directory, run:

    npm run dev

Wait until the development server starts.

## STEP 8 — Open the Dashboard

Open your browser and visit:

    http://localhost:3000

The StressVision Dashboard should now be accessible.

The frontend communicates with the local Flask backend at:

    http://127.0.0.1:5000

Optional frontend API configuration:

Create or update frontend/.env.local with:

    NEXT_PUBLIC_API_URL=http://127.0.0.1:5000

Restart the frontend server after changing environment variables.

## STEP 9 — Allow Camera Access

- Open the dashboard in your browser.
- Allow camera permission when prompted.
- Make sure your webcam is connected and available.
- Deployed websites must use HTTPS for browser camera access.

## STEP 10 — Stop the Application

To stop the frontend, press:

    Ctrl + C

To stop the backend, press:

    Ctrl + C

Do this in their respective terminal windows.

## Troubleshooting

**Backend is not starting**
- Check that Python 3.11 is installed.
- Make sure the virtual environment is activated.
- Verify that backend dependencies are installed.

**Model loading error**
- Check that both required model files exist in the models directory.

**Frontend is not starting**
- Check that Node.js and npm are installed.
- Run npm install inside the frontend directory.

**Frontend cannot connect to backend**
- Make sure the Flask backend is running.
- Verify the API URL in frontend/.env.local.

**Camera is not working**
- Check browser camera permissions.
- Make sure another application is not using the webcam.

## Disclaimer

This is an experimental research prototype, not a clinical diagnostic tool. Do not use its outputs for medical diagnosis or high-stakes decisions.
