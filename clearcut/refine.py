"""Polishing the AI's answer: an adjustable edge and clean edge colours.

alpha = float32 map, 1 = subject, 0 = background.  rgb = uint8 picture.
"""
import cv2
import numpy as np


def _box(img, r):
    return cv2.boxFilter(img, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def adjust_alpha(alpha, strictness=0.0, shift=0.0, feather=0.0):
    """strictness -1..1: negative keeps more of the soft edge, positive makes it crisper.
    shift (pixels): negative shrinks the cut-out (removes a halo), positive grows it.
    feather (pixels): extra softness of the edge."""
    a = alpha
    if abs(shift) >= 0.5:
        k = int(round(abs(shift)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        a = cv2.erode(a, kernel) if shift < 0 else cv2.dilate(a, kernel)
    if strictness > 0:                                      # crisper: values near 0 / 1 are pushed to 0 / 1
        lo = 0.5 - 0.5 * min(strictness, 1.0)
        a = np.clip((a - lo) / max(1.0 - 2 * lo, 1e-3), 0, 1)
        a = a * a * (3 - 2 * a)                             # smoothstep: crisp but not jagged
    elif strictness < 0:                                    # softer: keeps more of the half-transparent edge
        a = np.clip(a, 0, 1) ** (1.0 + 0.8 * abs(strictness))
    if feather >= 0.3:
        a = cv2.GaussianBlur(a, (0, 0), feather)
    return np.clip(a, 0, 1).astype(np.float32)


def _blur_fusion(img, fg, blur_bg, alpha, r):
    a = alpha[..., None]
    blurred_a = _box(alpha, r)[..., None]
    blurred_f = _box(fg * a, r) / (blurred_a + 1e-5)
    blurred_b = _box(blur_bg * (1 - a), r) / ((1 - blurred_a) + 1e-5)
    f = blurred_f + a * (img - a * blurred_f - (1 - a) * blurred_b)
    return np.clip(f, 0, 1), blurred_b


def estimate_foreground(rgb, alpha):
    """Takes the old background's colour out of the soft edge pixels (no coloured halo, no fringes).
    Uses "blur fusion" (Forte & Pitie): returns the subject's own colours as float32 0..1."""
    img = rgb.astype(np.float32) / 255.0
    s = max(0.3, max(alpha.shape) / 1024.0)
    f, blur_b = _blur_fusion(img, img, img, alpha, max(4, int(round(90 * s))))
    f, _ = _blur_fusion(img, f, blur_b, alpha, max(2, int(round(6 * s))))
    return f
