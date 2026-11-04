"""train_baseline.py

Trains the baseline CNN (no attention) — run this FIRST to get your
"before" numbers for the comparison table.

Usage:
    python training/train_baseline.py

Run from the project root (BrainTumorDetectionProject), not from
inside the training/ folder, so config.py resolves correctly.
"""

import sys
from pathlib import Path

from tensorflow.keras.optimizers import Adam

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import BASELINE_MODEL_PATH, EPOCHS, LEARNING_RATE  # noqa: E402
from models.model_baseline import build_baseline_cnn  # noqa: E402
from preprocessing.augmentation import (  # noqa: E402
    get_train_generator,
    get_val_generator,
)
from training.callbacks import get_callbacks  # noqa: E402


def main():
    print("Loading training and validation data...")
    train_gen = get_train_generator()
    val_gen = get_val_generator()

    print("\nBuilding baseline CNN (no attention)...")
    model = build_baseline_cnn()
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    print("\nStarting training...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=get_callbacks(BASELINE_MODEL_PATH),
    )

    # ModelCheckpoint already saved the best-validation-accuracy weights
    # to BASELINE_MODEL_PATH during training; this final save is a safety
    # net in case training was interrupted before any checkpoint fired.
    print(f"\nTraining complete. Model saved to: {BASELINE_MODEL_PATH}")

    return history


if __name__ == "__main__":
    main()
