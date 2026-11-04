"""callbacks.py

Standard Keras callbacks shared by both train_baseline.py and
train_enhanced.py, so training behavior stays identical between the two
runs — any accuracy difference in the final comparison table should come
from the model architecture, not from one run stopping early and the
other not.
"""

import sys
from pathlib import Path

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import EARLY_STOPPING_PATIENCE  # noqa: E402


def get_callbacks(checkpoint_path: Path):
    """Build the standard callback list used during training.

    Args:
        checkpoint_path: Where to save the best-performing weights
            (by validation accuracy) during training.

    Returns:
        A list of Keras callbacks: EarlyStopping, ModelCheckpoint, and
        ReduceLROnPlateau.
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    return [
        EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            str(checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1,
        ),
    ]
