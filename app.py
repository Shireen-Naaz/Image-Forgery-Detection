import base64
import csv
import io

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

import db
import model
from lbp import preprocess_full

ALLOWED = {"jpg", "jpeg", "png", "bmp", "webp"}
VIEW = 240  # size of the images sent to the browser

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB
db.init_db()


def _png_b64(arr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", arr)
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii")


def _heat_rgba(heat: np.ndarray) -> np.ndarray:
    """0-1 heat map -> colourised BGRA image; unimportant areas are transparent."""
    big = cv2.resize(heat, (VIEW, VIEW), interpolation=cv2.INTER_CUBIC)
    big = np.clip(big, 0, 1)
    colour = cv2.applyColorMap((big * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (np.sqrt(big) * 230).astype(np.uint8)
    return np.dstack([colour, alpha])


def _safe_cell(value) -> str:
    """Stop spreadsheet formula injection when history is opened in Excel."""
    text = str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@") else text


@app.route("/")
def index():
    return render_template("index.html")


# ---- 1. Generate image train & test model ---------------------------------
@app.route("/api/train", methods=["POST"])
def train():
    epochs = int((request.get_json(silent=True) or {}).get("epochs", 10))
    epochs = max(1, min(epochs, 100))
    if not model.start_training_thread(epochs):
        return jsonify(error="Training is already running."), 409
    return jsonify(started=True)


@app.route("/api/status")
def status():
    return jsonify(
        train=model.TRAIN_STATE,
        dataset=model.dataset_counts(),
        model_ready=model.model_file() is not None,
        metrics=model.load_metrics(),
    )


# ---- 2 + 3. Upload test image & classify ----------------------------------
@app.route("/api/classify", methods=["POST"])
def classify():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="No image uploaded."), 400
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED:
        return jsonify(error="Unsupported file type. Use JPG, PNG, BMP or WEBP."), 400

    bgr = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify(error="That file is not a readable image."), 400

    cnn_input, lbp, gray, face_found = preprocess_full(bgr)
    try:
        idx, conf, probs = model.predict(cnn_input)
    except RuntimeError as exc:
        return jsonify(error=str(exc)), 409

    label = model.LABELS[idx]
    if request.form.get("save", "1") != "0":
        db.add_prediction(file.filename, label, conf, face_found)

    out = dict(
        label=label,
        is_fake=idx == 0,
        confidence=round(conf * 100, 1),
        probs={"fake": round(probs[0] * 100, 1), "real": round(probs[1] * 100, 1)},
        face_found=face_found,
        face_image=_png_b64(cv2.resize(gray, (VIEW, VIEW), interpolation=cv2.INTER_CUBIC)),
        lbp_image=_png_b64(cv2.resize(lbp, (VIEW, VIEW), interpolation=cv2.INTER_NEAREST)),
    )
    if request.form.get("explain", "1") != "0":
        out["heatmap"] = _png_b64(_heat_rgba(model.occlusion_map(cnn_input, idx)))
    return jsonify(out)


# ---- history ---------------------------------------------------------------
@app.route("/api/history")
def history():
    return jsonify(db.recent(20))


@app.route("/api/history.csv")
def history_csv():
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "filename", "result", "confidence_percent", "face_detected", "time"])
    for r in db.recent(1000):
        writer.writerow([r["id"], _safe_cell(r["filename"]), r["label"], round(r["confidence"] * 100, 1),
                         "yes" if r["face_found"] else "no", r["created_at"]])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=history.csv"})


@app.route("/api/history", methods=["DELETE"])
def clear_history():
    db.clear()
    return jsonify(ok=True)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File too large (max 10 MB)."), 413


if __name__ == "__main__":
    app.run(debug=False, threaded=True)