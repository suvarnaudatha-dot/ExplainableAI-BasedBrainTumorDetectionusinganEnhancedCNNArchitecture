
import cv2
import numpy as np
from pathlib import Path

IMAGE_SIZE = (224, 224)


def preprocess_image(image_path):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to read the MRI image.")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMAGE_SIZE)
    image = image.astype(np.float32) / 255.0

    return image


def preprocess_dataset(image_paths):
    processed_images = []

    for image_path in image_paths:
        try:
            image = preprocess_image(image_path)
            processed_images.append(image)
        except (FileNotFoundError, ValueError) as error:
            print(f"Skipping {image_path}: {error}")

    if not processed_images:
        return np.empty((0, 224, 224, 3), dtype=np.float32)

    return np.array(processed_images, dtype=np.float32)


if __name__ == "__main__":
    print("MRI Image Preprocessing Module")
    print("Image size:", IMAGE_SIZE)
    print("Normalization: Pixel values scaled between 0 and 1")
