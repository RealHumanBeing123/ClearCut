"""Asking the AI: which pixels belong to the main subject?  Returns an 'alpha' map:
1.0 = fully the subject, 0.0 = background, values in between = soft edges (hair, glass, ...)."""
import cv2
import numpy as np

from . import models, refine


def _prepare(rgb, m):
    x = cv2.resize(rgb, (m.input_size, m.input_size), interpolation=cv2.INTER_AREA if max(rgb.shape[:2]) > m.input_size
                   else cv2.INTER_CUBIC).astype(np.float32)
    x = x / (max(float(x.max()), 1e-6) if m.norm == "max" else 255.0)
    x = (x - np.array(m.mean, np.float32)) / np.array(m.std, np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def raw_alpha(rgb, key=models.DEFAULT, root=None):
    """The AI's answer at the AI's own size (small and a bit blurry): float32 0..1, shape (S, S)."""
    m = models.BY_KEY[key]
    sess = models.session(key, root)
    out = sess.run(None, {sess.get_inputs()[0].name: _prepare(rgb, m)})[0]
    out = np.squeeze(out).astype(np.float32)
    lo, hi = float(out.min()), float(out.max())
    return (out - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(out)


def _plain(rgb, key, root):
    """The AI's answer stretched to the picture's own size: float32 0..1, shape (H, W)."""
    a = raw_alpha(rgb, key, root)
    h, w = rgb.shape[:2]
    return np.clip(cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC if max(h, w) > a.shape[0] else cv2.INTER_AREA), 0, 1)


def _only_people(rgb, alpha, helper, root):
    """Keeps the separate objects of `alpha` that are mostly people, and drops the others (a dog, a chair, the table ...).
    Whole objects are kept or dropped, so nothing is cut off with a straight line. If the helper sees nobody, nothing is removed."""
    people = _plain(rgb, helper, root) > 0.5
    if people.mean() < 0.015:
        return alpha
    h, w = alpha.shape
    k = max(3, int(max(h, w) * 0.02)) | 1
    near = cv2.dilate(people.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    solid = (alpha > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    keep = np.zeros((h, w), np.uint8)
    for i in range(1, n):
        comp = lab == i
        if (comp & near).sum() >= 0.3 * st[i, cv2.CC_STAT_AREA]:
            keep[comp] = 1
    if not keep.any():
        return alpha
    r = max(3, int(max(h, w) * 0.006)) | 1                    # the soft edge pixels around the kept objects stay
    zone = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))).astype(np.float32)
    return alpha * cv2.GaussianBlur(zone, (0, 0), r / 3.0).clip(0, 1) * 1.0 + 0.0


def predict_alpha(rgb, key=models.DEFAULT, root=None):
    """The finished answer for the whole picture: float32 0..1, shape (H, W)."""
    m = models.BY_KEY[key]
    a = _plain(rgb, key, root)
    if m.extra:
        a = _only_people(rgb, a, m.extra, root)
    if m.guide:
        a = refine.sharpen_to_picture(rgb, a, m.guide)
    if m.cleanup:
        a = refine.clean_mask(a)
    return a.astype(np.float32)
