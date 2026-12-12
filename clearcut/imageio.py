"""Opening and saving pictures."""
import os

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
Image.MAX_IMAGE_PIXELS = 400_000_000


def is_image(path) -> bool:
    return os.path.splitext(str(path))[1].lower() in IMAGE_EXTS


def load(path):
    """uint8 RGB array (rotated the way the camera meant it). Transparent parts become white."""
    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode in ("RGBA", "LA", "P") or "transparency" in im.info:
        im = im.convert("RGBA")
        base = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(base, im)
    return np.asarray(im.convert("RGB"))


FORMATS = {"png": "PNG (transparent)", "webp": "WebP (transparent, smaller)", "jpg": "JPG (no transparency)"}


def save(array, path, quality=95):
    """array: uint8 RGBA or RGB. The format comes from the file name. JPG cannot be transparent: white is used."""
    ext = os.path.splitext(str(path))[1].lower()
    im = Image.fromarray(array)
    if ext in (".jpg", ".jpeg"):
        if im.mode == "RGBA":
            base = Image.new("RGB", im.size, (255, 255, 255))
            base.paste(im, mask=im.split()[3])
            im = base
        im.save(path, quality=quality, subsampling=0)
    elif ext == ".webp":
        im.save(path, quality=quality, method=4)
    else:
        im.save(path)
