import os
import threading
import cv2
import numpy as np
from flask import Flask, request, jsonify


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_PATH = os.path.join(BASE_DIR, "models", "best.pt")
CNN_PATH = os.path.join(BASE_DIR, "models", "custom_cnn_best.keras")

CNN_SIZE = (128, 128)

CLASS_NAMES = {
    0: "Face",
    1: "Left Eye",
    2: "Right Eye",
    3: "Mouth",
}


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)

@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = os.environ.get("FRONTEND_ORIGIN", "*")
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


# ============================================================
# LOAD MODELS
# ============================================================

print("\n" + "=" * 60)
print("StressVision Backend")
print("=" * 60)

yolo_model = None
cnn_model = None
model_lock = threading.Lock()


def load_models():
    global yolo_model, cnn_model

    with model_lock:
        import tensorflow as tf
        from ultralytics import YOLO
        if yolo_model is None:
            print("Loading YOLO11n...")
            yolo_model = YOLO(YOLO_PATH)
            print("YOLO11n loaded")

        if cnn_model is None:
            print("Loading Custom CNN...")
            cnn_model = tf.keras.models.load_model(CNN_PATH)
            print("Custom CNN loaded")


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "ok",
        "service": "StressVision Backend",
        "yolo_model": "YOLO11n",
        "cnn_model": "Custom CNN",
        "cnn_input_size": "128x128",
        "classes": [
            "Face",
            "Left Eye",
            "Right Eye",
            "Mouth"
        ]
    })


# ============================================================
# PREDICTION API
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # ----------------------------------------------------
        # CHECK IMAGE
        # ----------------------------------------------------

        if "image" not in request.files:

            return jsonify({
                "success": False,
                "error": "No image provided."
            }), 400


        file = request.files["image"]

        image_bytes = file.read()

        if not image_bytes:

            return jsonify({
                "success": False,
                "error": "Empty image."
            }), 400


        # ----------------------------------------------------
        # DECODE IMAGE
        # ----------------------------------------------------

        np_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            np_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:

            return jsonify({
                "success": False,
                "error": "Unable to decode image."
            }), 400


        # ----------------------------------------------------
        # YOLO DETECTION
        # ----------------------------------------------------

        load_models()

        results = yolo_model.predict(
            source=frame,
            conf=0.25,
            verbose=False,
            device="cpu"
        )

        result = results[0]

        detections = []

        detection_status = {
            "Face": False,
            "Left Eye": False,
            "Right Eye": False,
            "Mouth": False
        }


        if result.boxes is not None:

            for box in result.boxes:

                cls_id = int(box.cls[0])

                confidence = float(
                    box.conf[0]
                )

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                class_name = CLASS_NAMES.get(
                    cls_id,
                    f"Class {cls_id}"
                )

                detection_status[
                    class_name
                ] = True


                detections.append({

                    "class_id": cls_id,

                    "class_name": class_name,

                    "confidence": round(
                        confidence,
                        4
                    ),

                    "box": [
                        x1,
                        y1,
                        x2,
                        y2
                    ]

                })


        # ----------------------------------------------------
        # CUSTOM CNN
        #
        # IMPORTANT:
        # CNN receives FULL FRAME.
        # It was trained on full images.
        # ----------------------------------------------------

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        resized = cv2.resize(
            rgb,
            CNN_SIZE
        )

        input_image = (
            resized.astype(
                np.float32
            ) / 255.0
        )

        input_image = np.expand_dims(
            input_image,
            axis=0
        )


        prediction = cnn_model.predict(
            input_image,
            verbose=0
        )

        probability_high = float(
            np.asarray(
                prediction
            ).reshape(-1)[0]
        )

        probability_high = float(
            np.clip(
                probability_high,
                0.0,
                1.0
            )
        )


        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        return jsonify({

            "success": True,

            "probability_high": round(
                probability_high,
                6
            ),

            "detections": detections,

            "detection_status":
                detection_status,

            "num_detections":
                len(detections)

        })


    except Exception as e:

        print(
            "\nPrediction error:",
            str(e)
        )

        return jsonify({

            "success": False,

            "error": str(e)

        }), 500


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    print("\n")
    print("StressVision Backend running at:")
    port = int(os.environ.get("PORT", 5000))
    print(f"http://0.0.0.0:{port}")
    print("\nHealth:")
    print(f"http://127.0.0.1:{port}/health")
    print("\n")

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False,
        threaded=True
    )