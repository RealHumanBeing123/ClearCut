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


def sharpen_to_picture(rgb, alpha, strength=1.0):
    """The AI answers at a small size, so its edge is blurry. This lets the real picture decide exactly where the edge runs
    (a guided filter: the edge snaps to the colour edges of the photo). strength 0..1 = how much of it is applied."""
    h, w = alpha.shape
    r = max(2, int(round(max(h, w) * 0.006)))
    guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    guide = cv2.GaussianBlur(guide, (0, 0), 0.7)
    eps = 2e-4
    out = alpha
    for _ in range(3):                                      # a few rounds: each one moves the edge closer to the photo's edge
        mean_g, mean_a = _box(guide, r), _box(out, r)
        cov = _box(guide * out, r) - mean_g * mean_a
        var = _box(guide * guide, r) - mean_g * mean_g
        k = cov / (var + eps)
        b = mean_a - k * mean_g
        out = np.clip(_box(k, r) * guide + _box(b, r), 0, 1)
    return np.clip(alpha * (1 - strength) + out * strength, 0, 1).astype(np.float32)


def clean_mask(alpha, hole=0.004, island=0.003):
    """Fills small holes inside the subject and removes small stray specks away from it.
    hole / island = the biggest size to fix, as a share of the whole picture."""
    h, w = alpha.shape
    total = float(h * w)
    a = alpha.copy()
    solid = (a > 0.5).astype(np.uint8)
    if not solid.any():
        return a
    # holes: background areas that do not touch the picture's border
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - solid, connectivity=4)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        touches = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        if not touches and area <= hole * total:
            a[lab == i] = 1.0
    # specks: small subject pieces when a much bigger piece exists
    n, lab, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if n > 2:
        biggest = st[1:, cv2.CC_STAT_AREA].max()
        for i in range(1, n):
            area = st[i, cv2.CC_STAT_AREA]
            if area <= island * total and area * 8 < biggest:
                a[lab == i] = 0.0
    return a
