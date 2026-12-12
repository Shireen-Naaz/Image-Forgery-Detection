"""LBPNet: a CNN trained on LBP images to classify faces as fake (0) or real (1).

Dataset layout (same two classes as the report):
    dataset/fake/*.jpg
    dataset/real/*.jpg
"""
import json
import os
import threading

import cv2
import numpy as np

from lbp import IMG_SIZE, preprocess

BASE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE, "dataset")
MODEL_DIR = os.path.join(BASE, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "lbpnet.keras")
H5_PATH = os.path.join(MODEL_DIR, "lbpnet.h5")   # models trained on older TensorFlow (e.g. Kaggle) are saved as .h5


def model_file():
    """Path of the trained model that exists (.keras preferred, else .h5), or None."""
    for p in (MODEL_PATH, H5_PATH):
        if os.path.exists(p):
            return p
    return None
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

CLASSES = ["fake", "real"]          # index 0 = fake, 1 = real (as in the report)
LABELS = {0: "Forgery face image", 1: "Real face image"}
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

_MODEL = None
_lock = threading.Lock()
TRAIN_STATE = {"status": "idle", "epoch": 0, "epochs": 0, "message": "", "metrics": None, "history": []}


# --------------------------------------------------------------------------- #
def _tf():
    try:
        import tensorflow as tf  # noqa: WPS433 (lazy import: app still starts without it)
        return tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is not installed. Run: pip install tensorflow") from exc


def build_model():
    """LBPNet architecture (48x48x1 LBP image -> 2-class softmax)."""
    tf = _tf()
    L = tf.keras.layers
    model = tf.keras.Sequential([
        L.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
        L.Conv2D(32, (3, 3), activation="relu"),
        L.MaxPooling2D((2, 2)),
        L.Conv2D(32, (3, 3), activation="relu"),
        L.MaxPooling2D((2, 2)),
        L.Flatten(),
        L.Dense(256, activation="relu"),
        L.Dropout(0.3),
        L.Dense(2, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def dataset_counts():
    counts = {}
    for name in CLASSES:
        folder = os.path.join(DATASET_DIR, name)
        counts[name] = len([f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT)]) if os.path.isdir(folder) else 0
    return counts


def load_dataset():
    """Read every image, crop face, build LBP -> (X, y)."""
    X, y = [], []
    for label, name in enumerate(CLASSES):
        folder = os.path.join(DATASET_DIR, name)
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith(IMAGE_EXT):
                continue
            img = cv2.imread(os.path.join(folder, fname))
            if img is None:
                continue
            x, _, _ = preprocess(img)
            X.append(x)
            y.append(label)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def compute_metrics(y_true, y_pred):
    """Accuracy / precision / recall / F1 with 'fake' as the positive class."""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
    kw = dict(pos_label=0, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, **kw)), 4),
        "recall": round(float(recall_score(y_true, y_pred, **kw)), 4),
        "f1": round(float(f1_score(y_true, y_pred, **kw)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),  # rows=actual fake,real
        "test_samples": int(len(y_true)),
    }


# --------------------------------------------------------------------------- #
def train(epochs=10, test_size=0.2):
    """Train in the calling thread. Progress goes to TRAIN_STATE."""
    global _MODEL
    from sklearn.model_selection import train_test_split

    TRAIN_STATE.update(status="running", epoch=0, epochs=epochs, message="Loading images and computing LBP...", metrics=None, history=[])
    try:
        tf = _tf()
        X, y = load_dataset()
        if len(set(y.tolist())) < 2 or len(y) < 20:
            raise RuntimeError(f"Need images in both dataset/fake and dataset/real (at least ~20 total). Found: {dataset_counts()}")

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
        model = build_model()

        class Progress(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                TRAIN_STATE["history"].append({
                    "loss": float(logs.get("loss", 0)),
                    "val_loss": float(logs.get("val_loss", 0)),
                    "acc": float(logs.get("accuracy", logs.get("acc", 0))),
                    "val_acc": float(logs.get("val_accuracy", logs.get("val_acc", 0))),
                })
                TRAIN_STATE.update(epoch=epoch + 1, message=f"Epoch {epoch + 1}/{epochs} - loss {logs.get('loss', 0):.4f} - acc {logs.get('accuracy', 0):.4f}")

        model.fit(X_tr, y_tr, epochs=epochs, batch_size=32, validation_data=(X_te, y_te), verbose=0, callbacks=[Progress()])

        metrics = compute_metrics(y_te, np.argmax(model.predict(X_te, verbose=0), axis=1))
        metrics["train_samples"] = int(len(y_tr))
        os.makedirs(MODEL_DIR, exist_ok=True)
        model.save(MODEL_PATH)
        with open(METRICS_PATH, "w") as fh:
            json.dump(metrics, fh)
        with _lock:
            _MODEL = model
        TRAIN_STATE.update(status="done", message="Model generated on train & test data.", metrics=metrics)
    except Exception as exc:  # reported to the UI
        TRAIN_STATE.update(status="error", message=str(exc))


def start_training_thread(epochs=10):
    if TRAIN_STATE["status"] == "running":
        return False
    threading.Thread(target=train, args=(epochs,), daemon=True).start()
    return True


def _load_h5_weights(model, path):
    """Copy weights from a legacy Keras .h5 file into a freshly built LBPNet."""
    import h5py
    arrays = []
    with h5py.File(path, "r") as f:
        g = f["model_weights"] if "model_weights" in f else f
        for lname in g.attrs["layer_names"]:
            lname = lname.decode() if isinstance(lname, bytes) else lname
            lg = g[lname]
            for wname in lg.attrs["weight_names"]:
                wname = wname.decode() if isinstance(wname, bytes) else wname
                arrays.append(np.array(lg[wname]))
    i = 0
    for layer in model.layers:
        n = len(layer.weights)
        if n:
            layer.set_weights(arrays[i:i + n])
            i += n
    if i != len(arrays):
        raise ValueError("Weights in the .h5 file do not match the LBPNet architecture")
    return model


def get_model():
    """Load the trained model (cached). Returns None if none has been trained yet."""
    global _MODEL
    with _lock:
        path = model_file()
        if _MODEL is None and path:
            try:
                _MODEL = _tf().keras.models.load_model(path, compile=False)  # inference only
            except Exception:
                # .h5 files saved by older Keras (e.g. Kaggle) may not load in newer Keras.
                # Rebuild the same architecture and copy the weights in directly.
                if not path.endswith(".h5"):
                    raise
                _MODEL = _load_h5_weights(build_model(), path)
        return _MODEL


def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as fh:
            return json.load(fh)
    return None


def predict(cnn_input):
    """cnn_input: (48,48,1). Returns (class_index, confidence 0-1, probs[fake, real])."""
    model = get_model()
    if model is None:
        raise RuntimeError("No trained model yet. Click 'Generate Train & Test Model' first.")
    probs = model.predict(cnn_input[None, ...], verbose=0)[0]
    idx = int(np.argmax(probs))
    return idx, float(probs[idx]), [float(p) for p in probs]


def occlusion_map(cnn_input, class_idx, patch=8, stride=4):
    """Explain a prediction: hide each patch of the LBP image and measure how much the
    confidence in `class_idx` drops. Big drop = that region supported the decision.
    Returns a (48,48) float array normalised to 0-1."""
    model = get_model()
    size = cnn_input.shape[0]
    base = float(model.predict(cnn_input[None, ...], verbose=0)[0][class_idx])
    fill = float(cnn_input.mean())
    starts = list(range(0, size - patch + 1, stride))
    batch, coords = [], []
    for y in starts:
        for x in starts:
            m = cnn_input.copy()
            m[y:y + patch, x:x + patch, :] = fill
            batch.append(m)
            coords.append((y, x))
    probs = model.predict(np.array(batch, dtype=np.float32), verbose=0)[:, class_idx]
    heat = np.zeros((size, size), dtype=np.float32)
    count = np.zeros((size, size), dtype=np.float32)
    for (y, x), p in zip(coords, probs):
        heat[y:y + patch, x:x + patch] += base - float(p)
        count[y:y + patch, x:x + patch] += 1
    heat = np.clip(heat / np.maximum(count, 1), 0, None)
    peak = float(heat.max())
    return heat / peak if peak > 1e-6 else heat