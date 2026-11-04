"""app.py

Flask application entry point.

Both trained models are loaded ONCE here, at startup, and stored in
app.config — not reloaded on every request, which would be far too slow
for a model this size. This is the standard pattern for serving a Keras
model through Flask.

Run with:
    python app/app.py

Then open http://127.0.0.1:5000 in a browser.
"""

import sys
from pathlib import Path

from flask import Flask

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import BASELINE_MODEL_PATH, ENHANCED_MODEL_PATH  # noqa: E402

# Importing models.cbam registers the custom ChannelAveragePooling /
# ChannelMaxPooling layers with Keras BEFORE load_model() is called —
# required for enhanced_cnn_cbam.h5 to load correctly.
from models import cbam  # noqa: E402,F401
from tensorflow.keras.models import load_model  # noqa: E402

from app.routes import main_bp  # noqa: E402


def create_app() -> Flask:
    """Application factory: builds the Flask app, loads both models once,
    and registers all routes.
    """
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

    print("Loading baseline model...")
    app.config["BASELINE_MODEL"] = load_model(BASELINE_MODEL_PATH, compile=False)

    print("Loading enhanced (CBAM) model...")
    app.config["ENHANCED_MODEL"] = load_model(ENHANCED_MODEL_PATH, compile=False)

    print("Both models loaded successfully.")

    app.register_blueprint(main_bp)
    return app


if __name__ == "__main__":
    flask_app = create_app()
    flask_app.run(debug=True, host="127.0.0.1", port=5000)
