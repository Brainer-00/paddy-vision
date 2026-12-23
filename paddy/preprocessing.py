"""Shared image transformations; ImageNet normalization belongs to each backbone."""
import cv2
import numpy as np
from PIL import Image, ImageOps

MODES = ('rgb', 'gaussian_canny')


def prepare_image(src, size=224, mode='rgb'):
    """Shared preprocessing for dataset files and later live PIL image uploads."""
    rgb = np.asarray(ImageOps.exif_transpose(src).convert('RGB').resize((size,size), Image.Resampling.BILINEAR))
    if mode == 'rgb':
        return rgb
    if mode == 'gaussian_canny':
        # Explicit benchmark choices, not asserted to exactly reproduce the paper.
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (11,11), 1.5)
        edges = cv2.Canny(blurred, 50, 150)
        return np.repeat(edges[...,None], 3, axis=-1)
    raise ValueError(mode)


def load_image(path, size=224, mode='rgb'):
    with Image.open(path) as src:
        return prepare_image(src,size,mode)
