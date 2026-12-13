# StressVision Dashboard

A computer vision-based application for facial feature detection and stress prediction.

## Features
- YOLO11n face and facial feature detection
- Custom CNN stress prediction
- Live webcam processing
- Flask prediction backend
- Streamlit interactive dashboard
- WebRTC camera streaming

## Requirements
- Python 3.11
- Git
- Webcam
- Internet connection

## 1. Clone Repository
    git clone https://github.com/kashishvashisth/StressVision_Dashboard.git
    cd StressVision_Dashboard

## 2. Create Virtual Environment
    python3.11 -m venv venv
    source venv/bin/activate

## 3. Install Dependencies
    pip install --upgrade pip
    pip install -r requirements.txt -r requirements-backend.txt

## 4. Configure TURN Credentials
Set your own Metered TURN credentials:

    export METERED_TURN_USERNAME="YOUR_USERNAME"
    export METERED_TURN_CREDENTIAL="YOUR_CREDENTIAL"

Never upload real credentials to GitHub.

## 5. Run the Application
    PORT=8501 bash start.sh

This starts the Flask backend on port 5000 and Streamlit dashboard on port 8501.

## 6. Open Dashboard
Visit http://localhost:8501 in your browser.

Allow camera permission and click the camera Start button.

## 7. Backend Health Check
Visit http://127.0.0.1:5000/health

## 8. Stop Application
Press Control + C in the terminal.

## Project Structure
- app.py - Streamlit dashboard
- backend.py - Flask prediction backend
- start.sh - Starts backend and dashboard
- requirements.txt - Dashboard dependencies
- requirements-backend.txt - Backend dependencies
- models/best.pt - YOLO model
- models/custom_cnn_best.keras - CNN model

## Troubleshooting
- Check browser camera permissions if the webcam does not start.
- Check terminal logs if the backend does not start.
- Verify TURN credentials if WebRTC fails.
- Ensure both model files are present in the models directory.

Note: Successful local camera operation does not guarantee camera connectivity on every public hosting platform.
