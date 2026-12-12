import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PySide6 = pytest.importorskip("PySide6")

from PIL import Image
from PySide6.QtCore import QPointF, QSettings, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from clearcut import models, ui


@pytest.fixture
def app():
    a = QApplication.instance() or QApplication([])
    return a


@pytest.fixture
def win(app, tmp_path, monkeypatch):
    s = QSettings(ui.ORG, ui.ORG)
    s.clear()
    from clearcut import theme
    theme.init(QSettings(ui.ORG, ui.ORG))
    w = ui.MainWindow()
    w.show()
    yield w
    w.close()


def wait(app, cond, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


def make_pic(tmp_path, name="p.png"):
    from skimage import data
    p = tmp_path / name
    Image.fromarray(data.astronaut()).save(p)
    return str(p)


def test_starts_empty(win):
    assert win.jobs == []
    assert not win.save_all.isEnabled() and not win.save_one.isEnabled()


def test_bad_file_is_skipped(win, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    bad = tmp_path / "x.png"
    bad.write_bytes(b"not a picture")
    win.add_paths([str(bad)])
    assert win.jobs == []


@pytest.mark.skipif(not models.is_ready("fast"), reason="model not downloaded")
def test_full_flow(win, app, tmp_path, monkeypatch):
    pic = make_pic(tmp_path)
    win.model.setCurrentIndex(win.model.findData("fast"))
    win.add_paths([pic])
    assert len(win.jobs) == 1
    assert wait(app, lambda: win.jobs[0].state == "ready" and win.finder is None)
    assert win.save_one.isEnabled()
    # a stroke with the erase brush makes the mask smaller
    j = win.jobs[0]
    before = ui.engine.finish_alpha(j.alpha, win.edit_settings(), j.edits).sum()
    win.tools["erase"].click()
    win.canvas.set_tool("erase")
    win.canvas.resize(800, 600)
    win.canvas.fit()
    win.canvas.radius = 60
    c = win.canvas
    center = QPointF(c.offset.x() + j.rgb.shape[1] * c.scale / 2, c.offset.y() + j.rgb.shape[0] * c.scale / 2)
    win.on_stroke([(j.rgb.shape[1] / 2, j.rgb.shape[0] / 2), (j.rgb.shape[1] / 2 + 5, j.rgb.shape[0] / 2)])
    after = ui.engine.finish_alpha(j.alpha, win.edit_settings(), j.edits).sum()
    assert after < before
    win.undo()
    assert abs(ui.engine.finish_alpha(j.alpha, win.edit_settings(), j.edits).sum() - before) < 1
    # views and background choices do not crash
    for v in ("original", "mask", "result"):
        win.views[v].setChecked(True)
        win.refresh_view()
    for bg in ("color", "blur", "transparent"):
        win.bg_buttons[bg].setChecked(True)
        win.refresh_view()
    # save
    win.fmt.setCurrentIndex(win.fmt.findData("png"))
    win.mask.setChecked(True)
    win.save([0])
    assert wait(app, lambda: win.saver is None)
    names = sorted(os.listdir(tmp_path))
    assert "p_cutout.png" in names and any("mask" in n for n in names), names
    out = Image.open(tmp_path / "p_cutout.png")
    assert out.mode == "RGBA" and out.size == (512, 512)
    a = np.asarray(out)[..., 3]
    assert a.min() == 0 and a.max() == 255


@pytest.mark.skipif(not models.is_ready("fast"), reason="model not downloaded")
def test_theme_switch(win, app):
    from clearcut import theme
    theme.apply("dark")
    app.processEvents()
    assert theme.is_dark()
    theme.apply("light")
    assert not theme.is_dark()
