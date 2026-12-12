"""The cut-out pipeline: ask the AI -> polish the edge -> apply your touch-ups -> put it on a background -> save.
No window code here."""
import os
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from . import compose, imageio, matting, models, refine


@dataclass
class Settings:
    model: str = models.DEFAULT
    strictness: float = 0.3          # -1 softer edge ... +1 crisper edge
    shift: float = 0.0               # pixels per 1000 px of picture width: <0 shrinks the cut-out, >0 grows it
    feather: float = 0.0             # extra edge softness (same units)
    fix_edges: bool = True           # remove the old background's colour from the edge
    background: str = "transparent"  # "transparent", "color", "blur" or "image"
    color: tuple = (255, 255, 255)
    image_path: str = ""             # for background == "image"
    blur: float = 25.0
    shadow: float = 0.0              # 0 = none, 0.35 = soft
    crop: bool = False               # trim empty space around the subject
    margin: int = 0                  # extra space kept around the subject when cropping (pixels)


def _scaled(value, shape):
    return value * max(shape[:2]) / 1000.0


class Edits:
    """Your touch-ups: places you painted 'keep' (green brush) or 'erase' (red brush)."""

    def __init__(self, shape):
        self.keep = np.zeros(shape[:2], np.uint8)
        self.erase = np.zeros(shape[:2], np.uint8)
        self.history = []                 # snapshots for undo

    def __bool__(self):
        return bool(self.keep.any() or self.erase.any())

    def snapshot(self):
        self.history.append((self.keep.copy(), self.erase.copy()))
        del self.history[:-30]

    def undo(self):
        if self.history:
            self.keep, self.erase = self.history.pop()
            return True
        return False

    def clear(self):
        if self:
            self.snapshot()
        self.keep[:] = 0
        self.erase[:] = 0

    def paint(self, kind, points, radius):
        """kind 'keep' or 'erase'. points: [(x, y), ...] in picture pixels, joined by a line."""
        target, other = (self.keep, self.erase) if kind == "keep" else (self.erase, self.keep)
        r = max(1, int(round(radius)))
        pts = [(int(round(x)), int(round(y))) for x, y in points]
        for layer, value in ((target, 255), (other, 0)):
            if len(pts) == 1:
                cv2.circle(layer, pts[0], r, value, -1, cv2.LINE_AA)
            else:
                for a, b in zip(pts, pts[1:]):
                    cv2.line(layer, a, b, value, 2 * r + 1, cv2.LINE_AA)
                    cv2.circle(layer, b, r, value, -1, cv2.LINE_AA)


def find_subject(rgb, settings=None, root=None):
    """Ask the AI. Returns the raw alpha (float32 0..1, same size as the picture)."""
    return matting.predict_alpha(rgb, (settings or Settings()).model, root)


def finish_alpha(alpha_ai, settings, edits=None):
    """The AI's answer + the edge sliders + your touch-ups -> the final alpha."""
    a = refine.adjust_alpha(alpha_ai, settings.strictness, _scaled(settings.shift, alpha_ai.shape),
                            _scaled(settings.feather, alpha_ai.shape))
    if edits:
        h, w = a.shape
        keep = edits.keep if edits.keep.shape == (h, w) else cv2.resize(edits.keep, (w, h), interpolation=cv2.INTER_LINEAR)
        erase = edits.erase if edits.erase.shape == (h, w) else cv2.resize(edits.erase, (w, h), interpolation=cv2.INTER_LINEAR)
        sigma = max(0.6, _scaled(1.0, a.shape) * 0.6)
        k = cv2.GaussianBlur(keep.astype(np.float32) / 255.0, (0, 0), sigma)       # soft brush edge
        e = cv2.GaussianBlur(erase.astype(np.float32) / 255.0, (0, 0), sigma)
        a = np.maximum(a, k) * (1.0 - e)
    return np.clip(a, 0, 1).astype(np.float32)


def render(rgb, alpha, settings, bg_image=None):
    """The picture as it will be saved: uint8 RGBA (transparent) or RGB (new background)."""
    if settings.background == "transparent":
        out = compose.cutout_rgba(rgb, alpha, settings.fix_edges)
        if settings.shadow > 0:                         # a shadow needs something to fall on: add it as soft black alpha
            sh = compose.shadow_layer(alpha, settings.shadow)
            out_a = np.maximum(out[..., 3] / 255.0, sh)
            colour = out[..., :3].astype(np.float32) * (out[..., 3:4] / 255.0) / np.maximum(out_a[..., None], 1e-4)
            out = np.dstack([np.clip(colour, 0, 255).astype(np.uint8), (out_a * 255 + 0.5).astype(np.uint8)])
        if settings.crop:
            out = compose.crop_to_subject(out, settings.margin)
        return out
    bg = compose.make_background(settings.background, rgb.shape, rgb, settings.color, bg_image, settings.blur)
    out = compose.composite(rgb, alpha, bg, settings.fix_edges, settings.shadow)
    if settings.crop:
        box = compose.subject_box(alpha, margin=settings.margin)
        if box:
            out = out[box[1]:box[3], box[0]:box[2]]
    return out


def load_background_image(settings):
    if settings.background == "image" and settings.image_path:
        return imageio.load(settings.image_path)
    return None


def output_path(src, folder=None, fmt="png", suffix="_cutout"):
    stem = os.path.splitext(os.path.basename(src))[0]
    folder = folder or os.path.dirname(os.path.abspath(src))
    path = os.path.join(folder, f"{stem}{suffix}.{fmt}")
    base, ext = os.path.splitext(path)
    n = 2
    while os.path.exists(path):                          # never overwrite
        path = f"{base} ({n}){ext}"
        n += 1
    return path


def save_mask(alpha, path):
    imageio.save((np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)[..., None].repeat(3, axis=2), path)


def process_file(path, settings, folder=None, fmt="png", save_mask_too=False, edits=None, alpha_ai=None, root=None):
    """Whole job for one file. Returns the list of files written."""
    rgb = imageio.load(path)
    alpha_ai = alpha_ai if alpha_ai is not None and alpha_ai.shape == rgb.shape[:2] else find_subject(rgb, settings, root)
    alpha = finish_alpha(alpha_ai, settings, edits)
    out = render(rgb, alpha, settings, load_background_image(settings))
    if out.shape[2] == 4 and fmt == "jpg":
        fmt = "png"                                      # a jpg cannot be transparent: keep the transparency
    target = output_path(path, folder, fmt)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    imageio.save(out, target)
    written = [target]
    if save_mask_too:
        mask_target = output_path(path, folder, "png", suffix="_mask")
        save_mask(alpha, mask_target)
        written.append(mask_target)
    return written
