"""train_enhanced.py

Trains the enhanced CNN (BatchNorm + CBAM + Dropout) — this is your
proposed model. Run this AFTER train_baseline.py, using identical
hyperparameters (both come from config.py), so the only difference
between the two runs is the architecture itself.

Usage:
    python training/train_enhanced.py

Run from the project root (BrainTumorDetectionProject), not from
inside the training/ folder, so config.py resolves correctly.
"""

import sys
from pathlib import Path

from tensorflow.keras.optimizers import Adam

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import EPOCHS, ENHANCED_MODEL_PATH, LEARNING_RATE  # noqa: E402
from models.model_enhanced import build_enhanced_cnn  # noqa: E402
from preprocessing.augmentation import (  # noqa: E402
    get_train_generator,
    get_val_generator,
)
from training.callbacks import get_callbacks  # noqa: E402


def main():
    print("Loading training and validation data...")
    train_gen = get_train_generator()
    val_gen = get_val_generator()

    print("\nBuilding enhanced CNN (BatchNorm + CBAM + Dropout)...")
    model = build_enhanced_cnn()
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
        callbacks=get_callbacks(ENHANCED_MODEL_PATH),
    )

    # ModelCheckpoint already saved the best-validation-accuracy weights
    # to ENHANCED_MODEL_PATH during training; this final save is a safety
    # net in case training was interrupted before any checkpoint fired.
    model.save(ENHANCED_MODEL_PATH)
    print(f"\nTraining complete. Model saved to: {ENHANCED_MODEL_PATH}")

    return history


if __name__ == "__main__":
    main()
