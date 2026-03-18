import cv2
import numpy as np
from PIL import Image

from config import MODEL_INPUT_SHAPE


def preprocess_image(image: Image.Image):
    """
    Apply preprocessing techniques: resizing, normalization, and noise reduction.
    """
    # 1. Convert PIL to OpenCV format (BGR)
    img_array = np.array(image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    # 2. Resizing
    img_resized = cv2.resize(img_bgr, MODEL_INPUT_SHAPE)

    # 3. Noise Reduction (Gaussian Blur)
    img_blurred = cv2.GaussianBlur(img_resized, (5, 5), 0)

    # 4. Normalization (0-1 range)
    img_normalized = img_blurred.astype(np.float32) / 255.0

    # 5. Expand dimensions for batch [1, H, W, C]
    img_final = np.expand_dims(img_normalized, axis=0)

    return img_final


def augment_image(img_array):
    """
    Apply data augmentation using OpenCV and NumPy.
    Accepts and returns a uint8 BGR image array of shape (H, W, 3).
    Used during training to improve model robustness.
    Augmentations: Random horizontal/vertical flip, rotation (±20°), zoom (±20%).
    """
    import random

    # Random horizontal flip
    if random.random() > 0.5:
        img_array = cv2.flip(img_array, 1)

    # Random vertical flip
    if random.random() > 0.5:
        img_array = cv2.flip(img_array, 0)

    # Random rotation ±20 degrees
    angle = random.uniform(-20, 20)
    h, w = img_array.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img_array = cv2.warpAffine(img_array, M, (w, h))

    # Random zoom ±20%
    zoom = random.uniform(0.8, 1.2)
    zh, zw = int(h * zoom), int(w * zoom)
    img_array = cv2.resize(img_array, (zw, zh))
    # Crop or pad back to original size
    if zoom > 1.0:
        y1 = (zh - h) // 2
        x1 = (zw - w) // 2
        img_array = img_array[y1 : y1 + h, x1 : x1 + w]
    else:
        pad_y = (h - zh) // 2
        pad_x = (w - zw) // 2
        img_array = cv2.copyMakeBorder(
            img_array, pad_y, h - zh - pad_y, pad_x, w - zw - pad_x, cv2.BORDER_REFLECT
        )
    return img_array


def validate_image_quality(image: Image.Image) -> tuple[bool, str]:
    """
    Checks if the image passes basic quality metrics required for inference:
    - Not too dark (Mean brightness > 30)
    - Not too bright (Mean brightness < 225)
    - Not too blurry (Variance of Laplacian > 50)
    - Has some basic green pixel dominance
    Returns (True, "") or (False, "Error Message")
    """
    img_array = np.array(image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Brightness/Darkness Check
    mean_brightness = np.mean(gray)
    if mean_brightness < 30:
        return False, "Image is too dark. Please upload a better lit photo."
    if mean_brightness > 225:
        return False, "Image is overexposed (too bright). Please adjust lighting."

    # 2. Blur Check using Variance of Laplacian
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 50:
        return False, "Image is too blurry. Please upload a clear, focused photo."

    # 3. Basic Green Dominance Check
    img_hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    green_mask = cv2.inRange(img_hsv, np.array([25, 40, 40]), np.array([90, 255, 255]))
    yellow_mask = cv2.inRange(img_hsv, np.array([15, 50, 50]), np.array([30, 255, 255]))

    total_pixels = img_array.shape[0] * img_array.shape[1]
    if total_pixels == 0:
        return False, "Invalid image size."

    green_ratio = np.sum(green_mask > 0) / total_pixels
    yellow_ratio = np.sum(yellow_mask > 0) / total_pixels

    if (green_ratio + yellow_ratio) < 0.35:
        return (
            False,
            "Image lacks dominant green plant structure. Ensure it clearly focuses on a crop leaf, and not humans or vast backgrounds.",
        )

    return True, "Valid"
