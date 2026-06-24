import base64
import os

import cv2
import numpy as np
from flask import Flask, Response, flash, redirect, render_template, request, url_for

try:
    from ultralytics import YOLO
except ImportError as import_error:
    raise ImportError(
        "Missing dependencies. Install them with `pip install -r requirements.txt`."
    ) from import_error

app = Flask(__name__)
app.secret_key = "replace-this-with-a-secure-key"

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best.pt")
model = YOLO(MODEL_PATH)


def draw_results(frame, results):
    if not results:
        return frame

    res = results[0]
    boxes = getattr(res, "boxes", None)
    if boxes is None:
        return frame

    for box in boxes:
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        confidence = float(box.conf[0].cpu().numpy())
        class_id = int(box.cls[0].cpu().numpy())
        label = model.names.get(class_id, str(class_id))

        x1, y1, x2, y2 = xyxy
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{label} {confidence:.2f}",
            (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    return frame


def detect_image(image):
    results = model(image, conf=0.25)
    frame = draw_results(image.copy(), results)
    return frame, results


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        flash("No file part in the request.")
        return redirect(url_for("index"))

    file = request.files["image"]
    if file.filename == "":
        flash("No selected file.")
        return redirect(url_for("index"))

    file_bytes = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        flash("Uploaded file is not a valid image.")
        return redirect(url_for("index"))

    output_frame, results = detect_image(image)
    _, buffer = cv2.imencode(".jpg", output_frame)
    image_data = base64.b64encode(buffer).decode("utf-8")

    detections = []
    boxes = getattr(results[0], "boxes", None)
    if boxes is not None:
        for box in boxes:
            confidence = float(box.conf[0].cpu().numpy())
            class_id = int(box.cls[0].cpu().numpy())
            detections.append(
                {
                    "label": model.names.get(class_id, str(class_id)),
                    "confidence": f"{confidence:.2f}",
                }
            )

    return render_template(
        "result.html", image_data=image_data, detections=detections
    )


def gen_frames():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check that a camera is connected.")

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            output_frame, _ = detect_image(frame)
            success, buffer = cv2.imencode(".jpg", output_frame)
            if not success:
                continue

            frame_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )
    finally:
        cap.release()


@app.route("/video_feed")
def video_feed():
    return Response(
        gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/realtime")
def realtime():
    return render_template("realtime.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
