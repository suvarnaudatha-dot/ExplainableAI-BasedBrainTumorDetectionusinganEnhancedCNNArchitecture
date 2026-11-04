"""routes.py

Flask route definitions. Deliberately contains NO TensorFlow code —
every route only calls into inference_service.py and gradcam_service.py.
This means the underlying model can be retrained or swapped without
touching this file at all.
"""

import sys
from pathlib import Path

from flask import Blueprint, current_app, render_template, request

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import CLASS_NAMES  # noqa: E402
from models.model_baseline import (  # noqa: E402
    LAST_CONV_LAYER_NAME as BASELINE_LAST_CONV_LAYER_NAME,
)
from models.model_enhanced import (  # noqa: E402
    LAST_CONV_LAYER_NAME as ENHANCED_LAST_CONV_LAYER_NAME,
)

from app.inference_service import predict_from_bytes  # noqa: E402
from app.gradcam_service import save_gradcam_overlay, save_original_image  # noqa: E402

main_bp = Blueprint("main", __name__)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@main_bp.route("/", methods=["GET"])
def index():
    """Upload page."""
    return render_template("index.html")


@main_bp.route("/predict", methods=["POST"])
def predict():
    """Run the enhanced (CBAM) model on an uploaded MRI and show the
    prediction alongside its Grad-CAM explanation.
    """
    uploaded_file = request.files.get("mri_image")

    if uploaded_file is None or uploaded_file.filename == "":
        return render_template("index.html", error="Please choose an image file.")

    if not _allowed_file(uploaded_file.filename):
        return render_template(
            "index.html", error="Only .png, .jpg, .jpeg files are supported."
        )

    image_bytes = uploaded_file.read()

    enhanced_model = current_app.config["ENHANCED_MODEL"]
    result = predict_from_bytes(image_bytes, enhanced_model)

    original_filename = save_original_image(result)
    gradcam_filename = save_gradcam_overlay(
        result, enhanced_model, ENHANCED_LAST_CONV_LAYER_NAME
    )

    return render_template(
        "result.html",
        predicted_class=result["predicted_class"].replace("_", " ").title(),
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        original_image=original_filename,
        gradcam_image=gradcam_filename,
    )


@main_bp.route("/compare", methods=["POST"])
def compare():
    """Run BOTH the baseline and enhanced models on the same uploaded
    image, showing their predictions and Grad-CAM heatmaps side by side
    — this is the view that visually demonstrates what CBAM adds.
    """
    uploaded_file = request.files.get("mri_image")

    if uploaded_file is None or uploaded_file.filename == "":
        return render_template("index.html", error="Please choose an image file.")

    if not _allowed_file(uploaded_file.filename):
        return render_template(
            "index.html", error="Only .png, .jpg, .jpeg files are supported."
        )

    image_bytes = uploaded_file.read()

    baseline_model = current_app.config["BASELINE_MODEL"]
    enhanced_model = current_app.config["ENHANCED_MODEL"]

    baseline_result = predict_from_bytes(image_bytes, baseline_model)
    enhanced_result = predict_from_bytes(image_bytes, enhanced_model)

    original_filename = save_original_image(enhanced_result)
    baseline_gradcam_filename = save_gradcam_overlay(
        baseline_result, baseline_model, BASELINE_LAST_CONV_LAYER_NAME
    )
    enhanced_gradcam_filename = save_gradcam_overlay(
        enhanced_result, enhanced_model, ENHANCED_LAST_CONV_LAYER_NAME
    )

    return render_template(
        "compare.html",
        original_image=original_filename,
        baseline_pred=baseline_result["predicted_class"].replace("_", " ").title(),
        baseline_confidence=baseline_result["confidence"],
        baseline_gradcam=baseline_gradcam_filename,
        enhanced_pred=enhanced_result["predicted_class"].replace("_", " ").title(),
        enhanced_confidence=enhanced_result["confidence"],
        enhanced_gradcam=enhanced_gradcam_filename,
        class_names=CLASS_NAMES,
    )
