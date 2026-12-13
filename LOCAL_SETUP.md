# StressVision Dashboard

A real-time computer vision dashboard for facial feature detection and experimental stress-level analysis using deep learning.

## Features

- Real-time webcam video analysis
- YOLO11n-based detection of Face, Left Eye, Right Eye, and Mouth
- Custom CNN-based stress prediction
- Session-level analysis using the 75th percentile (P75)
- LOW/HIGH session classification
- Interactive Streamlit dashboard
- Flask backend for model inference
- WebRTC-based webcam streaming

## Requirements

Before starting, make sure you have:

- Python 3.11
- Git
- A working webcam
- Internet connection for installing dependencies
- A modern web browser (Chrome, Edge, Firefox, or Safari)

**Supported environments:**
- macOS
- Linux
- Windows using WSL2 (Ubuntu recommended)

## 1. Clone the Repository

Open Terminal (macOS/Linux) or your WSL2 Ubuntu terminal (Windows).

```bash
git clone https://github.com/kashishvashisth/StressVision_Dashboard.git
cd StressVision_Dashboard
```

## 2. Check Python Version

```bash
python3.11 --version
```

Python 3.11 is recommended for this project.

If Python 3.11 is not installed, install it before continuing.

## 3. Create a Virtual Environment

```bash
python3.11 -m venv venv
```

Activate the environment:

**macOS / Linux / WSL2:**

```bash
source venv/bin/activate
```

After activation, `(venv)` should appear in your terminal.

## 4. Upgrade pip

```bash
python -m pip install --upgrade pip
```

## 5. Install Project Dependencies

Install both frontend and backend dependencies:

```bash
pip install -r requirements.txt -r requirements-backend.txt
```

This may take a few minutes because the project uses computer vision and deep learning libraries.

## 6. Check Model Files

Make sure these model files are available:

```text
models/
├── best.pt
└── custom_cnn_best.keras
```

Both model files are required for prediction.

## 7. Start the Application

Run the following command from the project root directory:

```bash
PORT=8501 bash start.sh
```

This starts:

- Flask backend on port 5000
- Streamlit dashboard on port 8501

The backend health check is performed automatically by the startup script.

Keep this terminal running while using the application.

## 8. Open the Dashboard

Open your browser and visit:

http://localhost:8501

Allow camera permission when your browser asks for it.

Click the camera Start button to begin webcam streaming.

## 9. Check Backend Health

To verify that the backend is running, open:

http://127.0.0.1:5000/health

A successful response should show the backend status as OK.

## 10. Stop the Application

Go back to the terminal where the application is running.

Press:

```text
Control + C
```

This stops the running application.

## Project Structure

```text
StressVision_Dashboard/
│
├── app.py
├── backend.py
├── start.sh
├── requirements.txt
├── requirements-backend.txt
├── render.yaml
│
└── models/
    ├── best.pt
    └── custom_cnn_best.keras
```

## Troubleshooting

**1. Python command not found**

Check whether Python 3.11 is installed and available in your terminal.

**2. Dependency installation fails**

Upgrade pip and retry installing the requirements.

**3. Webcam does not start**

- Allow camera access in browser settings.
- Make sure no other application is using the webcam.
- Use `http://localhost:8501` rather than a remote HTTP address.
- Check terminal logs for WebRTC errors.

**4. Backend is not responding**

Check whether the Flask backend started successfully and whether port 5000 is available.

**5. Model file not found**

Verify that both model files exist inside the `models/` directory.

## Important Notes

- Metered TURN credentials are not required as a mandatory step for the basic local setup.
- WebRTC connectivity can depend on network and firewall conditions.
- Local webcam functionality does not guarantee that webcam streaming will work on every public hosting platform.
- Do not upload private credentials or secrets to GitHub.

---

**Repository:** https://github.com/kashishvashisth/StressVision_Dashboard

**Local Dashboard:** http://localhost:8501
