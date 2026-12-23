import cv2
import numpy as np
import onnxruntime as ort

CLASS_NAMES = {
    0: "Face",
    1: "Left Eye",
    2: "Right Eye",
    3: "Mouth",
}

class ONNXDetector:
    def __init__(self, model_path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            model_path,
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, frame, conf=0.25, iou=0.7):
        h, w = frame.shape[:2]
        scale = min(640 / h, 640 / w)

        nw, nh = round(w * scale), round(h * scale)
        resized = cv2.resize(frame, (nw, nh))

        dw, dh = (640 - nw) / 2, (640 - nh) / 2
        left, top = round(dw - 0.1), round(dh - 0.1)

        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = resized

        tensor = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = tensor.transpose(2, 0, 1)[None].astype(np.float32) / 255.0

        output = self.session.run(None, {self.input_name: tensor})[0]
        predictions = output[0].T

        scores = predictions[:, 4:8]
        class_ids = scores.argmax(axis=1)
        confidences = scores.max(axis=1)

        detections = []

        for class_id in range(4):
            indices = np.where(
                (class_ids == class_id) & (confidences >= conf)
            )[0]

            if len(indices) == 0:
                continue

            boxes = []
            class_scores = []

            for idx in indices:
                cx, cy, bw, bh = predictions[idx, :4]
                x1 = float(cx - bw / 2)
                y1 = float(cy - bh / 2)
                boxes.append([x1, y1, float(bw), float(bh)])
                class_scores.append(float(confidences[idx]))

            kept = cv2.dnn.NMSBoxes(
                boxes, class_scores, conf, iou
            )

            for kept_idx in np.array(kept).reshape(-1):
                idx = indices[int(kept_idx)]
                cx, cy, bw, bh = predictions[idx, :4]

                x1 = int(np.clip((cx - bw / 2 - left) / scale, 0, w))
                y1 = int(np.clip((cy - bh / 2 - top) / scale, 0, h))
                x2 = int(np.clip((cx + bw / 2 - left) / scale, 0, w))
                y2 = int(np.clip((cy + bh / 2 - top) / scale, 0, h))

                detections.append({
                    "class_id": int(class_id),
                    "class_name": CLASS_NAMES[class_id],
                    "confidence": round(float(confidences[idx]), 4),
                    "box": [x1, y1, x2, y2]
                })

        detections.sort(key=lambda item: item["confidence"], reverse=True)
        return detections[:300]
