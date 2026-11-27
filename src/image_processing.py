"""Image loading, validation and shared pixel-feature extraction."""
import base64
import io

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config
from .errors import ImageError

Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS


def load_upload(file_storage):
    """Validate a Flask FileStorage object and return an RGB PIL image."""
    if file_storage is None or not getattr(file_storage, "filename", ""):
        raise ImageError("No image was uploaded. Please choose a leaf image file.")
    name = file_storage.filename
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(config.ALLOWED_EXTENSIONS))
        raise ImageError(f"Unsupported file type '.{ext}'. Allowed types: {allowed}.")
    data = file_storage.read()
    if not data:
        raise ImageError("The uploaded file is empty.")
    return load_image_bytes(data)


def load_image_bytes(data):
    """Decode bytes into an RGB PIL image, raising ImageError for bad input."""
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError,
            Image.DecompressionBombError) as exc:
        raise ImageError("The file is not a valid image or it is corrupted.") from exc
    w, h = img.size
    if min(w, h) < config.MIN_IMAGE_SIDE:
        raise ImageError(
            f"The image is too small ({w}x{h}px). Use at least "
            f"{config.MIN_IMAGE_SIDE}x{config.MIN_IMAGE_SIDE}px."
        )
    return img


def resize_for_model(img, size):
    """Return a float32 batch (1, H, W, 3) with raw 0-255 values.

    Models trained by train_models.py contain their own rescaling layer, so no
    further normalisation is applied here.
    """
    h, w = size
    arr = np.asarray(img.resize((w, h), Image.BILINEAR), dtype=np.float32)
    return arr[np.newaxis, ...]


def limit_size(img, max_side):
    """Return an RGB uint8 array whose longest side is at most max_side."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    scale = max_side / float(max(h, w))
    if scale < 1.0:
        arr = cv2.resize(arr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                         interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(arr)


def pixel_features(rgb):
    """Per-pixel colour features (RGB, HSV, Lab, blurred RGB) -> (H*W, 12) float32.

    Used identically at training time and at prediction time.
    """
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    blur = cv2.GaussianBlur(rgb, (0, 0), 3)
    stacked = np.concatenate([rgb, hsv, lab, blur], axis=2)
    return stacked.reshape(-1, 12).astype(np.float32)


def overlay_segmentation(rgb, labels):
    """Tint lesion pixels red and leaf pixels green. labels: 0 bg, 1 leaf, 2 lesion."""
    out = rgb.astype(np.float32).copy()
    leaf = labels == 1
    lesion = labels == 2
    out[leaf] = 0.75 * out[leaf] + 0.25 * np.array([40, 170, 90], dtype=np.float32)
    out[lesion] = 0.35 * out[lesion] + 0.65 * np.array([220, 40, 40], dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def to_data_uri(rgb):
    """Encode an RGB uint8 array as a PNG data URI."""
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
