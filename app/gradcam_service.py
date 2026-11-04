"""gradcam_service.py

Thin adapter between Flask routes and explainability/gradcam.py. Takes
the outputs of an inference_service.predict_from_bytes() call, generates
a Grad-CAM overlay, saves it as a file the browser can display, and
returns the filename.
"""

import sys
import uuid
from pathlib import Path

import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))
from explainability.gradcam import generate_gradcam_overlay  # noqa: E402

UPLOADS_DIR = Path(__file__).resolve().parent / "static" / "uploads"


def save_gradcam_overlay(
    prediction_result: dict, model, last_conv_layer_name: str
) -> str:
    """Generate a Grad-CAM overlay and save it to static/uploads/.

    Args:
        prediction_result: The dict returned by
            inference_service.predict_from_bytes() — must contain
            "display_image", "model_batch", and "predicted_index".
        model: The same model that produced prediction_result (Grad-CAM
            must explain the model that actually made the prediction).
        last_conv_layer_name: See explainability/gradcam.py — use
            models.model_enhanced.LAST_CONV_LAYER_NAME or
            models.model_baseline.LAST_CONV_LAYER_NAME as appropriate.

    Returns:
        The filename (not full path) of the saved overlay image, e.g.
        "gradcam_a1b2c3d4.png" — suitable for use in a Flask template
        with url_for('static', filename=f'uploads/{name}').
    """
    overlay, _, _ = generate_gradcam_overlay(
        image_uint8_rgb=prediction_result["display_image"],
        preprocessed_batch=prediction_result["model_batch"],
        model=model,
        last_conv_layer_name=last_conv_layer_name,
        pred_index=prediction_result["predicted_index"],
    )

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"gradcam_{uuid.uuid4().hex[:10]}.png"
    save_path = UPLOADS_DIR / filename

    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(save_path), overlay_bgr)

    return filename


def save_original_image(prediction_result: dict) -> str:
    """Save the preprocessed (cropped+resized) original image for display
    next to the Grad-CAM overlay, so the user sees both side by side.

    Returns:
        The filename (not full path) of the saved image.
    """
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"original_{uuid.uuid4().hex[:10]}.png"
    save_path = UPLOADS_DIR / filename

    image_bgr = cv2.cvtColor(prediction_result["display_image"], cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(save_path), image_bgr)

    return filename
