import os
import base64
import time
import uuid
import threading
from collections import deque

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st

from camera_component import camera_component

from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="StressVision",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CONFIG
# ============================================================

def get_config_value(name):
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except Exception:
        return None


BACKEND_URL = get_config_value("BACKEND_URL") or "http://127.0.0.1:5000"
BACKEND_URL = BACKEND_URL.rstrip("/")

METERED_TURN_USERNAME = get_config_value("METERED_TURN_USERNAME")
METERED_TURN_CREDENTIAL = get_config_value("METERED_TURN_CREDENTIAL")
STRESS_THRESHOLD = 0.76
MAX_HISTORY = 300
API_TIMEOUT = 8
API_INTERVAL = 0.15


# ============================================================
# SESSION STORE
# Keeps the last session visible after STOP.
# ============================================================

class SessionStore:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.probability_history = []
            self.frames_analyzed = 0
            self.current_probability = None
            self.session_probability = None
            self.current_level = "WAITING"
            self.face_detected = False
            self.left_eye_detected = False
            self.right_eye_detected = False
            self.mouth_detected = False
            self.duration_seconds = 0.0
            self.has_data = False

    def update(
        self,
        probability,
        session_probability,
        level,
        face,
        left_eye,
        right_eye,
        mouth,
        duration_seconds,
    ):
        with self.lock:
            self.probability_history.append(float(probability))
            self.probability_history = self.probability_history[-MAX_HISTORY:]
            self.frames_analyzed += 1
            self.current_probability = float(probability)
            self.session_probability = session_probability
            self.current_level = level
            self.face_detected = face
            self.left_eye_detected = left_eye
            self.right_eye_detected = right_eye
            self.mouth_detected = mouth
            self.duration_seconds = float(duration_seconds)
            self.has_data = True

    def snapshot(self):
        with self.lock:
            return {
                "probability_history": list(self.probability_history),
                "frames_analyzed": self.frames_analyzed,
                "current_probability": self.current_probability,
                "session_probability": self.session_probability,
                "current_level": self.current_level,
                "face_detected": self.face_detected,
                "left_eye_detected": self.left_eye_detected,
                "right_eye_detected": self.right_eye_detected,
                "mouth_detected": self.mouth_detected,
                "duration_seconds": self.duration_seconds,
                "has_data": self.has_data,
            }


@st.cache_resource
def get_session_store(session_id):
    return SessionStore()


if "stressvision_session_id" not in st.session_state:
    st.session_state.stressvision_session_id = uuid.uuid4().hex

store = get_session_store(st.session_state.stressvision_session_id)


# ============================================================
# HTML RENDER HELPER
# ============================================================

def render_html(content):
    cleaned = "\n".join(
        line.strip()
        for line in content.splitlines()
        if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
<style>
.stApp {
    background:
        radial-gradient(circle at 10% 5%, rgba(31,86,150,0.20), transparent 30%),
        radial-gradient(circle at 90% 10%, rgba(84,56,150,0.17), transparent 30%),
        linear-gradient(135deg, #06101f 0%, #081426 48%, #0b1021 100%);
    color: #f5f7fb;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #06101d 0%, #07101b 55%, #050b14 100%);
    border-right: 1px solid rgba(255,255,255,0.07);
}

.sidebar-brand {
    padding: 8px 4px 28px 4px;
}

.sidebar-logo {
    font-size: 29px;
    font-weight: 800;
    letter-spacing: -1.3px;
    color: #f7f9fc;
}

.sidebar-logo span {
    color: #53e0b0;
}

.sidebar-subtitle {
    margin-top: 7px;
    color: #8290a5;
    font-size: 13px;
    line-height: 1.45;
}

.sidebar-section {
    color: #64738a;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 27px;
    margin-bottom: 9px;
}

.sidebar-info {
    padding: 6px 0;
    color: #9ba8bb;
    font-size: 13px;
}

.sidebar-info strong {
    color: #e7edf6;
}

.main-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 28px;
}

.main-title {
    font-size: 35px;
    line-height: 1.1;
    font-weight: 800;
    letter-spacing: -1.3px;
    color: #f8fafc;
}

.main-subtitle {
    margin-top: 9px;
    font-size: 14px;
    color: #8795a9;
}

.ready-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 9px 15px;
    border-radius: 999px;
    border: 1px solid rgba(83,224,176,0.28);
    background: rgba(83,224,176,0.08);
    color: #65e7bc;
    font-size: 12px;
    font-weight: 700;
}

.ready-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #55e1b0;
    box-shadow: 0 0 10px rgba(83,224,176,0.9);
}

.card {
    background: linear-gradient(145deg, rgba(20,40,66,0.88), rgba(8,21,38,0.91));
    border: 1px solid rgba(150,180,220,0.12);
    border-radius: 20px;
    box-shadow:
        0 18px 45px rgba(0,0,0,0.22),
        inset 0 1px 0 rgba(255,255,255,0.025);
    padding: 22px;
}

.card-title {
    color: #eef3f9;
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 5px;
}

.card-subtitle {
    color: #718198;
    font-size: 12px;
}

.status-card {
    min-height: 320px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
}

.stress-label {
    color: #8190a5;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 10px;
}

.stress-level {
    font-size: 39px;
    font-weight: 800;
    letter-spacing: -1px;
    margin-bottom: 15px;
}

.waiting { color: #8b99ac; }

.low {
    color: #53e0b0;
    text-shadow: 0 0 24px rgba(83,224,176,0.20);
}

.high {
    color: #ff6f91;
    text-shadow: 0 0 24px rgba(255,111,145,0.18);
}

.probability-text {
    color: #aeb9c9;
    font-size: 13px;
}

.probability-value {
    color: #f5f7fb;
    font-weight: 700;
}

.detection-card {
    padding: 19px;
}

.detection-title {
    font-size: 14px;
    color: #edf2f7;
    font-weight: 700;
    margin-bottom: 14px;
}

.detection-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
}

.detection-pill {
    border-radius: 13px;
    padding: 12px 8px;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.07);
    background: rgba(255,255,255,0.025);
}

.detection-pill.active {
    border-color: rgba(83,224,176,0.20);
    background: rgba(83,224,176,0.055);
}

.detection-pill.inactive {
    opacity: 0.5;
}

.detection-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    margin-right: 5px;
}

.dot-active {
    background: #53e0b0;
    box-shadow: 0 0 8px rgba(83,224,176,0.8);
}

.dot-inactive {
    background: #69778b;
}

.detection-name {
    color: #dce4ed;
    font-size: 11px;
    font-weight: 600;
}

.metric-card {
    background: linear-gradient(145deg, rgba(18,38,63,0.84), rgba(8,20,36,0.90));
    border: 1px solid rgba(150,180,220,0.10);
    border-radius: 18px;
    padding: 19px 20px;
    min-height: 108px;
}

.metric-label {
    color: #718198;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 9px;
}

.metric-value {
    color: #f3f6fa;
    font-size: 25px;
    font-weight: 750;
}

.metric-small {
    color: #66758b;
    font-size: 11px;
    margin-top: 5px;
}

.pipeline {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 9px;
    flex-wrap: wrap;
    margin-top: 18px;
}

.pipeline-step {
    padding: 10px 13px;
    border-radius: 11px;
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.075);
    color: #c9d3df;
    font-size: 11px;
    font-weight: 600;
}

.pipeline-arrow {
    color: #4f6988;
    font-size: 15px;
}

.about-text {
    color: #9aa8ba;
    font-size: 14px;
    line-height: 1.7;
}

.about-text strong {
    color: #edf2f7;
}

/* Keep the webcam component compact and centered. */
[data-testid="stVideo"] {
    max-height: 560px;
}

video {
    max-height: 560px;
}

.stButton > button {
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.09);
    background: rgba(255,255,255,0.045);
    color: #e8edf4;
    font-weight: 650;
}

.stButton > button:hover {
    border-color: rgba(83,224,176,0.35);
    color: #ffffff;
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# BACKEND HEALTH CHECK
# ============================================================

def check_backend():
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=20)
        return response.status_code == 200
    except Exception:
        return False


backend_online = check_backend()


# ============================================================
# VIDEO PROCESSOR
# ============================================================

class StressVisionProcessor(VideoProcessorBase):

    def __init__(self):
        # A new processor means a new webcam session.
        store.reset()

        self.probability_history = deque(maxlen=MAX_HISTORY)
        self.frames_analyzed = 0
        self.start_time = time.time()

        self.current_probability = None
        self.session_probability = None
        self.current_level = "WAITING"

        self.face_detected = False
        self.left_eye_detected = False
        self.right_eye_detected = False
        self.mouth_detected = False

        self.backend_error = False
        self.last_api_time = 0

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")
        current_time = time.time()

        if current_time - self.last_api_time >= API_INTERVAL:

            self.last_api_time = current_time

            try:
                success, encoded = cv2.imencode(
                    ".jpg",
                    img,
                    [cv2.IMWRITE_JPEG_QUALITY, 75],
                )

                if not success:
                    return frame.from_ndarray(img, format="bgr24")

                response = requests.post(
                    f"{BACKEND_URL}/predict",
                    files={
                        "image": (
                            "frame.jpg",
                            encoded.tobytes(),
                            "image/jpeg",
                        )
                    },
                    timeout=API_TIMEOUT,
                )

                if response.status_code == 200:

                    data = response.json()

                    if data.get("success"):

                        self.backend_error = False

                        probability = float(
                            data.get("probability_high", 0.0)
                        )

                        probability = float(
                            np.clip(probability, 0.0, 1.0)
                        )

                        self.current_probability = probability
                        self.probability_history.append(probability)
                        self.frames_analyzed += 1

                        detection_status = data.get(
                            "detection_status",
                            {},
                        )

                        self.face_detected = bool(
                            detection_status.get("Face", False)
                        )

                        self.left_eye_detected = bool(
                            detection_status.get("Left Eye", False)
                        )

                        self.right_eye_detected = bool(
                            detection_status.get("Right Eye", False)
                        )

                        self.mouth_detected = bool(
                            detection_status.get("Mouth", False)
                        )

                        detections = data.get("detections", [])

                        for detection in detections:

                            box = detection.get("box", [])

                            if len(box) != 4:
                                continue

                            x1, y1, x2, y2 = map(int, box)

                            class_name = detection.get(
                                "class_name",
                                "Region",
                            )

                            confidence = float(
                                detection.get(
                                    "confidence",
                                    0.0,
                                )
                            )

                            cv2.rectangle(
                                img,
                                (x1, y1),
                                (x2, y2),
                                (0, 255, 255),
                                2,
                            )

                            label = (
                                f"{class_name} "
                                f"{confidence:.2f}"
                            )

                            cv2.putText(
                                img,
                                label,
                                (
                                    x1,
                                    max(y1 - 8, 20),
                                ),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.50,
                                (0, 255, 255),
                                2,
                                cv2.LINE_AA,
                            )

                        if len(self.probability_history) >= 5:

                            self.session_probability = float(
                                np.percentile(
                                    list(self.probability_history),
                                    75,
                                )
                            )

                            if (
                                self.session_probability
                                >= STRESS_THRESHOLD
                            ):
                                self.current_level = "HIGH"
                                text_color = (
                                    90,
                                    100,
                                    255,
                                )
                            else:
                                self.current_level = "LOW"
                                text_color = (
                                    80,
                                    225,
                                    180,
                                )

                            cv2.rectangle(
                                img,
                                (15, 15),
                                (360, 95),
                                (5, 15, 28),
                                -1,
                            )

                            cv2.putText(
                                img,
                                (
                                    "ESTIMATED: "
                                    f"{self.current_level}"
                                ),
                                (28, 47),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.72,
                                text_color,
                                2,
                                cv2.LINE_AA,
                            )

                            cv2.putText(
                                img,
                                (
                                    "Session P75: "
                                    f"{self.session_probability:.2f}"
                                ),
                                (28, 75),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.53,
                                (215, 225, 235),
                                1,
                                cv2.LINE_AA,
                            )

                        # Persist every successful inference so the
                        # final values survive after the processor stops.
                        store.update(
                            probability=self.current_probability,
                            session_probability=self.session_probability,
                            level=self.current_level,
                            face=self.face_detected,
                            left_eye=self.left_eye_detected,
                            right_eye=self.right_eye_detected,
                            mouth=self.mouth_detected,
                            duration_seconds=(
                                time.time() - self.start_time
                            ),
                        )

                    else:
                        self.backend_error = True

                else:
                    self.backend_error = True

            except Exception:
                self.backend_error = True

        if self.backend_error:
            cv2.putText(
                img,
                "BACKEND CONNECTION ERROR",
                (
                    20,
                    img.shape[0] - 25,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (80, 100, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                img,
                "BACKEND CONNECTED",
                (
                    20,
                    img.shape[0] - 25,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (80, 225, 180),
                2,
                cv2.LINE_AA,
            )

        return frame.from_ndarray(img, format="bgr24")




class BrowserStressProcessor:
    """Processes JPEG frames received from the browser camera."""

    def __init__(self):
        store.reset()
        self.probability_history = deque(maxlen=MAX_HISTORY)
        self.start_time = time.time()
        self.frames_analyzed = 0
        self.current_probability = None
        self.session_probability = None
        self.current_level = "WAITING"
        self.face_detected = False
        self.left_eye_detected = False
        self.right_eye_detected = False
        self.mouth_detected = False
        self.backend_error = False
        self.annotated_frame = None

    def process_jpeg(self, image_bytes):
        try:
            encoded = np.frombuffer(image_bytes, dtype=np.uint8)
            img = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

            if img is None:
                raise ValueError("Invalid camera image")

            response = requests.post(
                f"{BACKEND_URL}/predict",
                files={
                    "image": ("frame.jpg", image_bytes, "image/jpeg")
                },
                timeout=API_TIMEOUT,
            )
            response.raise_for_status()

            data = response.json()
            if not data.get("success"):
                raise RuntimeError(data.get("error", "Prediction failed"))

            probability = float(
                np.clip(float(data.get("probability_high", 0.0)), 0.0, 1.0)
            )

            self.current_probability = probability
            self.probability_history.append(probability)
            self.frames_analyzed += 1

            detection_status = data.get("detection_status", {})
            self.face_detected = bool(detection_status.get("Face", False))
            self.left_eye_detected = bool(detection_status.get("Left Eye", False))
            self.right_eye_detected = bool(detection_status.get("Right Eye", False))
            self.mouth_detected = bool(detection_status.get("Mouth", False))

            # Restore the original yellow YOLO detection overlays.
            detections = data.get("detections", [])

            for detection in detections:
                box = detection.get("box", [])

                if len(box) != 4:
                    continue

                x1, y1, x2, y2 = map(int, box)

                class_name = detection.get("class_name", "Region")
                confidence = float(detection.get("confidence", 0.0))

                cv2.rectangle(
                    img,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 255),
                    2,
                )

                label = f"{class_name} {confidence:.2f}"

                cv2.putText(
                    img,
                    label,
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            if len(self.probability_history) >= 5:
                self.session_probability = float(
                    np.percentile(list(self.probability_history), 75)
                )

                if self.session_probability >= STRESS_THRESHOLD:
                    self.current_level = "HIGH"
                    text_color = (90, 100, 255)
                else:
                    self.current_level = "LOW"
                    text_color = (80, 225, 180)

                cv2.rectangle(
                    img, (15, 15), (360, 95), (5, 15, 28), -1
                )

                cv2.putText(
                    img,
                    f"ESTIMATED: {self.current_level}",
                    (28, 47),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    text_color,
                    2,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    img,
                    f"Session P75: {self.session_probability:.2f}",
                    (28, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.53,
                    (215, 225, 235),
                    1,
                    cv2.LINE_AA,
                )

            cv2.putText(
                img,
                "BACKEND CONNECTED",
                (20, img.shape[0] - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (80, 225, 180),
                2,
                cv2.LINE_AA,
            )

            store.update(
                probability=self.current_probability,
                session_probability=self.session_probability,
                level=self.current_level,
                face=self.face_detected,
                left_eye=self.left_eye_detected,
                right_eye=self.right_eye_detected,
                mouth=self.mouth_detected,
                duration_seconds=time.time() - self.start_time,
            )

            # Send the annotated frame back to the browser component.
            encoded_ok, annotated_buffer = cv2.imencode(
                ".jpg",
                img,
                [cv2.IMWRITE_JPEG_QUALITY, 80],
            )

            if encoded_ok:
                self.annotated_frame = (
                    "data:image/jpeg;base64,"
                    + base64.b64encode(annotated_buffer.tobytes()).decode("utf-8")
                )

            self.backend_error = False
            return True, None

        except Exception as exc:
            self.backend_error = True
            return False, str(exc)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    render_html(
        """
        <div class="sidebar-brand">
            <div class="sidebar-logo">
                Stress<span>Vision</span>
            </div>
            <div class="sidebar-subtitle">
                Computer-Vision-Based<br>
                Visual Stress Analysis
            </div>
        </div>
        """
    )

    st.markdown("### Navigation")

    dashboard_clicked = st.button(
        "🔴  Dashboard",
        use_container_width=True,
    )

    about_clicked = st.button(
        "⚪  About",
        use_container_width=True,
    )

    if "page" not in st.session_state:
        st.session_state.page = "Dashboard"

    if dashboard_clicked:
        st.session_state.page = "Dashboard"

    if about_clicked:
        st.session_state.page = "About"

    render_html(
        """
        <div class="sidebar-section">Analysis</div>
        <div class="sidebar-info">
            Facial cues → visual stress estimate
        </div>

        <div class="sidebar-section">Output</div>
        <div class="sidebar-info">
            <strong>LOW</strong> / <strong>HIGH</strong>
        </div>
        """
    )


# ============================================================
# ABOUT PAGE
# ============================================================

if st.session_state.page == "About":

    render_html(
        """
        <div class="main-header">
            <div>
                <div class="main-title">
                    About StressVision
                </div>
                <div class="main-subtitle">
                    Computer-vision-based visual stress cue analysis
                </div>
            </div>
        </div>
        """
    )

    render_html(
        """
        <div class="card about-text">
            <div class="card-title">Project Overview</div>
            <br>

            StressVision is a research prototype designed
            to analyze <strong>observable facial visual cues
            associated with stress</strong>.

            <br><br>

            <strong>YOLO11n</strong> detects:
            <ul>
                <li>Face</li>
                <li>Left Eye</li>
                <li>Right Eye</li>
                <li>Mouth</li>
            </ul>

            <strong>Custom CNN</strong> estimates the probability
            of the HIGH visual-stress class from the complete
            input frame.

            <br><br>

            Frame probabilities are aggregated using the
            <strong>75th percentile (P75)</strong>.

            A threshold of <strong>0.76</strong> is used for
            the LOW/HIGH session decision.

            <br><br>

            <strong>Important:</strong>
            StressVision is not a clinical diagnostic system.
            Its output is an estimate based on observable visual
            cues and is intended for research and demonstration
            purposes.
        </div>
        """
    )

    st.stop()


# ============================================================
# MAIN HEADER
# ============================================================

render_html(
    """
    <div class="main-header">
        <div>
            <div class="main-title">
                STRESS VISION DETECTION 
            </div>
            <div class="main-subtitle">
                Real-time analysis of observable facial cues
            </div>
        </div>

        <div class="ready-badge">
            <span class="ready-dot"></span>
            MODEL READY
        </div>
    </div>
    """
)


# ============================================================
# BACKEND CHECK
# ============================================================

if not backend_online:

    st.error("StressVision backend is not running.")

    st.markdown(
        "Start `backend.py` in another Terminal window."
    )

    st.code(
        "cd ~/Documents/StressVision_Dashboard\n"
        "source venv/bin/activate\n"
        "python backend.py"
    )

    st.stop()


# ============================================================
# TOP SECTION
# ============================================================

left_col, right_col = st.columns(
    [2.05, 1],
    gap="large",
)


# ============================================================
# LEFT — WEBCAM
# ============================================================

with left_col:

    render_html(
        """
        <div class="card">
            <div class="card-title">
                Live Webcam Analysis
            </div>

            <div class="card-subtitle">
                Face, eye and mouth detection with visual stress estimation
            </div>

            <div style="height:12px;"></div>
        </div>
        """
    )

    # Keep one processor for this Streamlit session.
    if "stressvision_browser_processor" not in st.session_state:
        st.session_state.stressvision_browser_processor = (
            BrowserStressProcessor()
        )

    if "stressvision_last_sequence" not in st.session_state:
        st.session_state.stressvision_last_sequence = -1

    if "stressvision_overlay_frame" not in st.session_state:
        st.session_state.stressvision_overlay_frame = None

    camera_value = camera_component(
        key="stressvision-camera",
        overlay_frame=st.session_state.stressvision_overlay_frame,
    )

    if isinstance(camera_value, dict):
        event_type = camera_value.get("type")

        if event_type == "error":
            st.error(f"Camera error: {camera_value.get('message', 'Unknown error')}")

        elif event_type == "frame":
            sequence = camera_value.get("sequence", -1)
            image_data = camera_value.get("image", "")

            if (
                image_data
                and sequence != st.session_state.stressvision_last_sequence
            ):
                st.session_state.stressvision_last_sequence = sequence

                try:
                    if "," in image_data:
                        image_data = image_data.split(",", 1)[1]

                    image_bytes = base64.b64decode(image_data)

                    processor_instance = (
                        st.session_state.stressvision_browser_processor
                    )

                    success, error = processor_instance.process_jpeg(image_bytes)

                    if success:
                        st.session_state.stressvision_overlay_frame = (
                            processor_instance.annotated_frame
                        )
                    else:
                        st.error(f"Prediction error: {error}")

                except Exception as exc:
                    st.error(f"Camera frame processing error: {exc}")

    # The existing dashboard below reads the persistent SessionStore.
    # ctx remains None so the original WebRTC processor is not selected.
    ctx = None



# ============================================================
# GET LIVE OR LAST SESSION DATA
# ============================================================

processor = None

if (
    ctx is not None
    and ctx.video_processor is not None
):
    processor = ctx.video_processor


if processor is not None:

    session_probability = processor.session_probability
    current_probability = processor.current_probability
    level = processor.current_level
    frames = processor.frames_analyzed

    face = processor.face_detected
    left_eye = processor.left_eye_detected
    right_eye = processor.right_eye_detected
    mouth = processor.mouth_detected

    duration_seconds = (
        time.time() - processor.start_time
    )

    probabilities = list(
        processor.probability_history
    )

else:

    # IMPORTANT:
    # After STOP, ctx.video_processor can disappear.
    # The persistent SessionStore keeps the final values visible.
    snapshot = store.snapshot()

    session_probability = snapshot["session_probability"]
    current_probability = snapshot["current_probability"]
    level = snapshot["current_level"]
    frames = snapshot["frames_analyzed"]

    face = snapshot["face_detected"]
    left_eye = snapshot["left_eye_detected"]
    right_eye = snapshot["right_eye_detected"]
    mouth = snapshot["mouth_detected"]

    duration_seconds = snapshot["duration_seconds"]

    probabilities = snapshot["probability_history"]

    if not snapshot["has_data"]:
        session_probability = None
        current_probability = None
        level = "WAITING"
        frames = 0
        face = False
        left_eye = False
        right_eye = False
        mouth = False
        duration_seconds = 0
        probabilities = []


# ============================================================
# RIGHT — STRESS STATUS
# ============================================================

with right_col:

    if level == "HIGH":
        level_class = "high"
    elif level == "LOW":
        level_class = "low"
    else:
        level_class = "waiting"

    session_text = (
        f"{session_probability * 100:.1f}%"
        if session_probability is not None
        else "--"
    )

    current_text = (
        f"{current_probability * 100:.1f}%"
        if current_probability is not None
        else "--"
    )

    render_html(
        f"""
        <div class="card status-card">

            <div class="stress-label">
                Estimated Visual Stress Level
            </div>

            <div class="stress-level {level_class}">
                {level}
            </div>

            <div class="probability-text">
                HIGH Stress Probability (P75)
            </div>

            <div class="probability-value"
                 style="font-size:24px;margin-top:5px;">
                {session_text}
            </div>

            <div style="height:17px;"></div>

            <div class="probability-text">
                Current Frame HIGH Probability
            </div>

            <div class="probability-value"
                 style="font-size:18px;margin-top:4px;">
                {current_text}
            </div>

        </div>
        """
    )


# ============================================================
# DETECTION STATUS
# ============================================================

st.markdown(
    "<div style='height:20px;'></div>",
    unsafe_allow_html=True,
)


def detection_pill(name, active):

    active_class = (
        "active" if active else "inactive"
    )

    dot_class = (
        "dot-active" if active else "dot-inactive"
    )

    return f"""
    <div class="detection-pill {active_class}">
        <span class="detection-dot {dot_class}"></span>
        <span class="detection-name">{name}</span>
    </div>
    """


render_html(
    f"""
    <div class="card detection-card">

        <div class="detection-title">
            Detection Status
        </div>

        <div class="detection-grid">
            {detection_pill("Face", face)}
            {detection_pill("Left Eye", left_eye)}
            {detection_pill("Right Eye", right_eye)}
            {detection_pill("Mouth", mouth)}
        </div>

    </div>
    """
)


# ============================================================
# METRICS
# ============================================================

st.markdown(
    "<div style='height:20px;'></div>",
    unsafe_allow_html=True,
)

metric1, metric2, metric3, metric4 = st.columns(
    4,
    gap="medium",
)

duration_minutes = int(duration_seconds // 60)
duration_remaining = int(duration_seconds % 60)

duration_text = (
    f"{duration_minutes:02d}:"
    f"{duration_remaining:02d}"
)


with metric1:

    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                Frames Analyzed
            </div>

            <div class="metric-value">
                {frames}
            </div>

            <div class="metric-small">
                Backend predictions
            </div>
        </div>
        """
    )


with metric2:

    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                Session Duration
            </div>

            <div class="metric-value">
                {duration_text}
            </div>

            <div class="metric-small">
                Minutes : seconds
            </div>
        </div>
        """
    )


with metric3:

    p75_display = (
        f"{session_probability * 100:.1f}%"
        if session_probability is not None
        else "--"
    )

    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                Session P75
            </div>

            <div class="metric-value">
                {p75_display}
            </div>

            <div class="metric-small">
                75th percentile
            </div>
        </div>
        """
    )


with metric4:

    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                Decision Threshold
            </div>

            <div class="metric-value">
                {STRESS_THRESHOLD:.2f}
            </div>

            <div class="metric-small">
                HIGH if P75 ≥ threshold
            </div>
        </div>
        """
    )


# ============================================================
# LOWER SECTION
# ============================================================

st.markdown(
    "<div style='height:20px;'></div>",
    unsafe_allow_html=True,
)

chart_col, pipeline_col = st.columns(
    [1.6, 1],
    gap="large",
)


# ============================================================
# LIVE / FINAL CHART
# ============================================================

with chart_col:

    render_html(
        """
        <div class="card">
            <div class="card-title">
                HIGH Probability
            </div>

            <div class="card-subtitle">
                Frame-level CNN probability across the session
            </div>

            <div style="height:12px;"></div>
        </div>
        """
    )

    if len(probabilities) > 0:

        chart_df = pd.DataFrame(
            {
                "HIGH Probability": probabilities
            }
        )

        st.line_chart(
            chart_df,
            height=270,
            use_container_width=True,
        )

    else:

        render_html(
            """
            <div style="
                height:220px;
                display:flex;
                align-items:center;
                justify-content:center;
                color:#65758b;
                font-size:13px;
                background:rgba(8,21,38,0.91);
                border-radius:0 0 20px 20px;
                margin-top:-20px;
                padding-top:20px;
            ">
                Start the webcam to begin analysis
            </div>
            """
        )


# ============================================================
# PIPELINE
# ============================================================

with pipeline_col:

    render_html(
        """
        <div class="card">

            <div class="card-title">
                Analysis Pipeline
            </div>

            <div class="card-subtitle">
                Backend inference architecture
            </div>

            <div class="pipeline">

                <div class="pipeline-step">Webcam</div>
                <div class="pipeline-arrow">→</div>

                <div class="pipeline-step">Streamlit</div>
                <div class="pipeline-arrow">→</div>

                <div class="pipeline-step">Flask API</div>
                <div class="pipeline-arrow">→</div>

                <div class="pipeline-step">YOLO11n</div>
                <div class="pipeline-arrow">→</div>

                <div class="pipeline-step">Custom CNN</div>
                <div class="pipeline-arrow">→</div>

                <div class="pipeline-step">P75</div>
                <div class="pipeline-arrow">→</div>

                <div class="pipeline-step">LOW / HIGH</div>

            </div>

        </div>
        """
    )


# ============================================================
# SIMPLE USER-FACING INFORMATION
# ============================================================

st.markdown(
    "<div style='height:20px;'></div>",
    unsafe_allow_html=True,
)

simple1, simple2 = st.columns(2, gap="large")

with simple1:
    render_html(
        """
        <div class="card">
            <div class="card-title">
                Facial Cue Analysis
            </div>
            <div class="card-subtitle">
                Real-time visual region detection
            </div>
            <div style="height:15px;"></div>
            <div class="about-text">
                StressVision detects the <strong>face, left eye,
                right eye and mouth</strong> from the live camera
                feed and displays the detected regions directly
                on the video.
            </div>
        </div>
        """
    )

with simple2:
    render_html(
        """
        <div class="card">
            <div class="card-title">
                Session Estimation
            </div>
            <div class="card-subtitle">
                Simple session-level visual estimate
            </div>
            <div style="height:15px;"></div>
            <div class="about-text">
                Frame-level visual probabilities are combined
                using the <strong>75th percentile (P75)</strong>
                to provide the session-level LOW/HIGH estimate.
            </div>
        </div>
        """
    )


# ============================================================
# DISCLAIMER
# ============================================================

st.markdown(
    "<div style='height:20px;'></div>",
    unsafe_allow_html=True,
)

render_html(
    """
    <div style="
        padding:15px 18px;
        border-radius:14px;
        border:1px solid rgba(255,255,255,0.07);
        background:rgba(255,255,255,0.025);
        color:#75849a;
        font-size:11px;
        line-height:1.6;
    ">
        <strong style="color:#aeb9c9;">
            Research Prototype Disclaimer:
        </strong>

        StressVision estimates visual stress levels
        from observable facial cues. The output is
        intended for research and demonstration purposes
        only and is not a clinical or medical diagnosis.
    </div>
    """
)
