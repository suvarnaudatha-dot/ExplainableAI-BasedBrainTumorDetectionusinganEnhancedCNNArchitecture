"""inference_service.py

Thin adapter between Flask routes and the trained model. This file has
NO Flask-specific code — it just takes a raw image (as bytes, the way a
file upload arrives) and returns a prediction. Keeping it this way means
the same function could be reused by a CLI script or a test without
dragging Flask along.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import CLASS_NAMES  # noqa: E402
from preprocessing.preprocessing import preprocess_for_inference  # noqa: E402


def predict_from_bytes(image_bytes: bytes, model):
    """Run a full prediction on raw uploaded image bytes.

    Args:
        image_bytes: Raw bytes of an uploaded image file (jpg/png).
        model: A loaded, trained Keras model (already compiled or not —
            prediction doesn't require compilation).

    Returns:
        A dict with:
            "predicted_class": str, e.g. "glioma"
            "confidence": float, 0-100, confidence of the top prediction
            "probabilities": dict mapping each class name -> float 0-100
            "display_image": (H, W, 3) uint8 RGB array, the preprocessed
                (cropped + resized) image, ready to show to the user or
                pass to the Grad-CAM service.
            "model_batch": (1, H, W, 3) float32 array in [0,1], the exact
                tensor that was fed to the model — the Grad-CAM service
                needs this same tensor to explain the same prediction.
    """
    file_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(file_array, cv2.IMREAD_COLOR)

    if image_bgr is None:
        raise ValueError("Could not decode the uploaded file as an image.")

    normalized = preprocess_for_inference(image_bgr)  # (H,W,3) float32 in [0,1]
    model_batch = np.expand_dims(normalized, axis=0)

    probabilities = model.predict(model_batch, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))

    display_image_bgr = (normalized * 255).astype("uint8")
    display_image_rgb = cv2.cvtColor(display_image_bgr, cv2.COLOR_BGR2RGB)

    probability_dict = {
        class_name: round(float(prob) * 100, 2)
        for class_name, prob in zip(CLASS_NAMES, probabilities)
    }

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "predicted_index": predicted_index,
        "confidence": round(float(probabilities[predicted_index]) * 100, 2),
        "probabilities": probability_dict,
        "display_image": display_image_rgb,
        "model_batch": model_batch,
    }
