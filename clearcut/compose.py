"""Putting the cut-out on a new background (or leaving it transparent)."""
import cv2
import numpy as np

from . import refine


def cutout_rgba(rgb, alpha, fix_edges=True):
    """uint8 RGBA picture: the subject with the given transparency."""
    if fix_edges:
        fg = (refine.estimate_foreground(rgb, alpha) * 255.0 + 0.5).astype(np.uint8)
    else:
        fg = rgb
    return np.dstack([fg, (np.clip(alpha, 0, 1) * 255.0 + 0.5).astype(np.uint8)])


def subject_box(alpha, threshold=0.05, margin=0):
    """(x0, y0, x1, y1) around the subject, or None when nothing was found."""
    ys, xs = np.nonzero(alpha > threshold)
    if len(ys) == 0:
        return None
    h, w = alpha.shape
    return (max(0, xs.min() - margin), max(0, ys.min() - margin), min(w, xs.max() + 1 + margin), min(h, ys.max() + 1 + margin))


def crop_to_subject(rgba, margin=0):
    box = subject_box(rgba[..., 3] / 255.0, margin=margin)
    if not box:
        return rgba
    x0, y0, x1, y1 = box
    return rgba[y0:y1, x0:x1]


def checkerboard(h, w, cell=12, light=(255, 255, 255), dark=(205, 205, 205)):
    yy, xx = np.indices((h, w))
    board = ((yy // cell + xx // cell) % 2).astype(bool)
    out = np.empty((h, w, 3), np.uint8)
    out[~board], out[board] = light, dark
    return out


def make_background(kind, shape, rgb=None, color=(255, 255, 255), image=None, blur=25):
    """kind: 'color', 'blur' (the original picture, blurred) or 'image' (your own picture, filled to size)."""
    h, w = shape[:2]
    if kind == "blur" and rgb is not None:
        k = max(1, int(blur * max(h, w) / 1000.0)) * 2 + 1
        return cv2.GaussianBlur(rgb, (k, k), 0)
    if kind == "image" and image is not None:
        ih, iw = image.shape[:2]
        s = max(w / iw, h / ih)                              # fill the whole area, crop the extra
        resized = cv2.resize(image[..., :3], (max(w, int(round(iw * s))), max(h, int(round(ih * s)))), interpolation=cv2.INTER_AREA
                             if s < 1 else cv2.INTER_CUBIC)
        y0, x0 = (resized.shape[0] - h) // 2, (resized.shape[1] - w) // 2
        return np.ascontiguousarray(resized[y0:y0 + h, x0:x0 + w])
    return np.full((h, w, 3), color, np.uint8)


def shadow_layer(alpha, opacity=0.35, blur=12, dx=0, dy=8):
    """A soft drop shadow (float 0..1) under the subject."""
    h, w = alpha.shape
    k = max(1, int(blur * max(h, w) / 1000.0)) * 2 + 1
    m = np.float32([[1, 0, dx * max(h, w) / 1000.0], [0, 1, dy * max(h, w) / 1000.0]])
    moved = cv2.warpAffine(alpha, m, (w, h), borderValue=0)
    return cv2.GaussianBlur(moved, (k, k), 0) * opacity


def composite(rgb, alpha, background, fix_edges=True, shadow=0.0):
    """Subject over `background` (uint8 HxWx3). Returns uint8 RGB."""
    fg = refine.estimate_foreground(rgb, alpha) * 255.0 if fix_edges else rgb.astype(np.float32)
    bg = background.astype(np.float32)
    if shadow > 0:
        bg = bg * (1 - shadow_layer(alpha, shadow)[..., None])
    a = np.clip(alpha, 0, 1)[..., None]
    return np.clip(fg * a + bg * (1 - a) + 0.5, 0, 255).astype(np.uint8)


def over_checkerboard(rgb, alpha, fix_edges=True, cell=12):
    """How a transparent picture looks in a viewer."""
    return composite(rgb, alpha, checkerboard(*alpha.shape, cell=cell), fix_edges)
