"""Asking the AI: which pixels belong to the main subject?  Returns an 'alpha' map:
1.0 = fully the subject, 0.0 = background, values in between = soft edges (hair, glass, ...)."""
import cv2
import numpy as np

from . import models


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


def predict_alpha(rgb, key=models.DEFAULT, root=None):
    """The AI's answer stretched to the picture's own size: float32 0..1, shape (H, W)."""
    a = raw_alpha(rgb, key, root)
    h, w = rgb.shape[:2]
    return np.clip(cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC if max(h, w) > a.shape[0] else cv2.INTER_AREA), 0, 1)
