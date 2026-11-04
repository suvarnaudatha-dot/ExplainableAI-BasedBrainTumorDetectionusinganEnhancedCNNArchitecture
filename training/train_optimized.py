
"""train_optimized.py

Trains the parameter-efficient CNN with BatchNorm and CBAM.
Keeps the original enhanced model unchanged.
"""

import sys
from pathlib import Path

from tensorflow.keras.optimizers import Adam

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import EPOCHS, LEARNING_RATE
from models.model_optimized import build_optimized_cnn
from preprocessing.augmentation import (
    get_train_generator,
    get_val_generator,
)
from training.callbacks import get_callbacks


# Save the optimized model separately
OPTIMIZED_MODEL_PATH = Path("saved_models/optimized_cnn_cbam.keras")


def main():
    print("Loading training and validation data...")

    train_gen = get_train_generator()
    val_gen = get_val_generator()

    print("\nBuilding optimized CNN (Compact Head + CBAM)...")

    model = build_optimized_cnn()

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    print("\nStarting optimized model training...")

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=get_callbacks(str(OPTIMIZED_MODEL_PATH)),
    )

    print("\nOptimized training complete.")
    print(f"Best checkpoint location: {OPTIMIZED_MODEL_PATH}")

    return history


if __name__ == "__main__":
    main()
