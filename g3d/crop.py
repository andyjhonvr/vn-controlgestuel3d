"""Recadrage du flux de la seconde caméra avant les mesures en pixels."""

import cv2
import numpy as np


def crop_to_size(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Centre le recadrage au format demandé, puis atteint (largeur, hauteur)."""
    width, height = size
    source_height, source_width = frame.shape[:2]
    if (source_width, source_height) == size:
        return frame

    crop_width = min(source_width, max(1, round(source_height * width / height)))
    crop_height = min(source_height, max(1, round(source_width * height / width)))
    x = (source_width - crop_width) // 2
    y = (source_height - crop_height) // 2
    cropped = frame[y:y + crop_height, x:x + crop_width]
    if (crop_width, crop_height) == size:
        return cropped

    interpolation = cv2.INTER_AREA if crop_width >= width and crop_height >= height else cv2.INTER_LINEAR
    return cv2.resize(cropped, size, interpolation=interpolation)
