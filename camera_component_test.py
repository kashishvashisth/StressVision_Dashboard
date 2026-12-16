import base64
import requests
import streamlit as st

from camera_component import camera_component

BACKEND_URL = "http://127.0.0.1:5000"

st.set_page_config(page_title="StressVision AI Camera Test", layout="centered")

st.title("StressVision — Live AI Camera Test")
st.caption("Browser Camera + YOLO11n + Custom CNN")

if "last_sequence" not in st.session_state:
    st.session_state.last_sequence = -1

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "prediction_error" not in st.session_state:
    st.session_state.prediction_error = None

value = camera_component(key="camera-test")

if isinstance(value, dict):
    event_type = value.get("type")

    if event_type == "status":
        st.info(f"Camera status: {value.get('status')}")

    elif event_type == "error":
        st.error(f"Camera error: {value.get('message')}")

    elif event_type == "frame":
        sequence = value.get("sequence", -1)
        image_data = value.get("image", "")

        if sequence != st.session_state.last_sequence and image_data:
            st.session_state.last_sequence = sequence

            try:
                if "," in image_data:
                    image_data = image_data.split(",", 1)[1]

                image_bytes = base64.b64decode(image_data)

                response = requests.post(
                    f"{BACKEND_URL}/predict",
                    files={
                        "image": (
                            "camera_frame.jpg",
                            image_bytes,
                            "image/jpeg"
                        )
                    },
                    timeout=60
                )

                response.raise_for_status()
                result = response.json()

                if not result.get("success"):
                    raise RuntimeError(result.get("error", "Prediction failed"))

                st.session_state.prediction = result
                st.session_state.prediction_error = None

            except Exception as exc:
                st.session_state.prediction_error = str(exc)

if st.session_state.prediction_error:
    st.error(f"Prediction error: {st.session_state.prediction_error}")

result = st.session_state.prediction

if result:
    st.success("AI prediction received successfully!")

    probability = result["probability_high"] * 100

    col1, col2 = st.columns(2)
    col1.metric("CNN High Probability", f"{probability:.2f}%")
    col2.metric("YOLO Detections", result["num_detections"])

    st.subheader("Detection Status")

    for name, detected in result["detection_status"].items():
        st.write(f"{name}: {'Detected' if detected else 'Not detected'}")

    st.subheader("Detection Details")

    if result["detections"]:
        st.dataframe(result["detections"], use_container_width=True)
    else:
        st.info("No YOLO detections in this frame.")

    st.caption(f"Processed camera frame: {st.session_state.last_sequence}")

else:
    st.info("Start the camera to receive your first AI prediction.")
