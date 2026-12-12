"""Local Binary Pattern (LBP) feature extraction and face preprocessing.

LBP (3x3, 8 neighbours): every pixel is compared with its 8 neighbours.
A neighbour that is >= the centre pixel contributes a 1 bit, otherwise 0.
The 8 bits form a number 0-255 which becomes the new pixel value. The result
is a texture image that highlights the tiny blending / smoothing artefacts
left behind by face manipulation.
"""
import os

import cv2
import numpy as np

IMG_SIZE = 48  # input size of LBPNet (same as in the project report)

# clockwise from the top-left neighbour
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]

_cascade = None


def lbp_image(gray: np.ndarray) -> np.ndarray:
    """Vectorised 3x3 LBP. Input: 2-D uint8 array. Output: uint8 LBP image."""
    g = np.pad(gray, 1, mode="edge").astype(np.int16)
    h, w = gray.shape
    centre = g[1:-1, 1:-1]
    out = np.zeros((h, w), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(_OFFSETS):
        neighbour = g[1 + dy: 1 + dy + h, 1 + dx: 1 + dx + w]
        out |= (neighbour >= centre).astype(np.uint8) << bit
    return out


def _get_cascade():
    global _cascade
    if _cascade is None:
        path = os.path.join(getattr(getattr(cv2, "data", None), "haarcascades", ""),
                            "haarcascade_frontalface_default.xml")
        c = cv2.CascadeClassifier(path) if os.path.exists(path) else None
        _cascade = c if (c is not None and not c.empty()) else False
    return _cascade or None


def crop_face(bgr: np.ndarray):
    """Return (face_bgr, found). Uses the largest detected face, else the whole image."""
    cascade = _get_cascade()
    if cascade is not None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(faces):
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            return bgr[y:y + h, x:x + w], True
    return bgr, False


def preprocess_full(bgr: np.ndarray, use_face_crop: bool = True):
    """BGR image -> (cnn_input[48,48,1] float32 0-1, lbp_uint8, gray_face_uint8, face_found)."""
    face, found = crop_face(bgr) if use_face_crop else (bgr, False)
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    lbp = lbp_image(gray)
    return (lbp.astype(np.float32) / 255.0)[..., None], lbp, gray, found


def preprocess(bgr: np.ndarray, use_face_crop: bool = True):
    """BGR image -> (cnn_input[48,48,1] float32 in 0-1, lbp_uint8[48,48], face_found)."""
    x, lbp, _, found = preprocess_full(bgr, use_face_crop)
    return x, lbp, found
