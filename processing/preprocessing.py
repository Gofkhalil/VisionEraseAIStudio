"""Filtres photométriques pour les images fournies au segmentateur SAM."""

import cv2
import numpy as np
from typing import Literal


FILTERS = ("none", "gaussian", "median", "bilateral", "clahe")
PreprocessingMethod = Literal["none", "gaussian", "median", "bilateral", "clahe"]

FILTER_SETTINGS = {
    "none": {},
    "gaussian": {"kernel": [5, 5], "sigma": 1.0},
    "median": {"kernel": 3},
    "bilateral": {"diameter": 7, "sigma_color": 40, "sigma_space": 40},
    "clahe": {"clip_limit": 2.0, "tile_grid": [8, 8]},
}


def preprocess(frame: np.ndarray, method: str = "none") -> np.ndarray:
    """Reçoit une image BGR uint8 et renvoie une copie de mêmes dimensions."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Image BGR uint8 à trois canaux requise.")
    if method == "none":
        return frame.copy()
    if method == "gaussian":
        settings = FILTER_SETTINGS[method]
        return cv2.GaussianBlur(frame, tuple(settings["kernel"]), sigmaX=settings["sigma"])
    if method == "median":
        return cv2.medianBlur(frame, FILTER_SETTINGS[method]["kernel"])
    if method == "bilateral":
        settings = FILTER_SETTINGS[method]
        return cv2.bilateralFilter(
            frame, settings["diameter"], settings["sigma_color"], settings["sigma_space"]
        )
    if method == "clahe":
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness, a, b = cv2.split(lab)
        settings = FILTER_SETTINGS[method]
        equalizer = cv2.createCLAHE(
            clipLimit=settings["clip_limit"], tileGridSize=tuple(settings["tile_grid"])
        )
        return cv2.cvtColor(
            cv2.merge((equalizer.apply(lightness), a, b)), cv2.COLOR_LAB2BGR
        )
    raise ValueError(f"Filtre inconnu : {method}")
