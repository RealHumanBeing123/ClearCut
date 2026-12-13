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


# ---------------------------------------------------------------- no model yet (the first-run situation)
@pytest.fixture
def fresh(win, tmp_path, monkeypatch):
    """A window on a computer where no AI model has been downloaded yet."""
    monkeypatch.setenv("CLEARCUT_HOME", str(tmp_path / "home"))
    asked = []
    monkeypatch.setattr(ui.MainWindow, "ask_download", lambda self: asked.append(1))
    win.model_changed()
    return win, asked


def test_first_run_shows_download_button(fresh, app, tmp_path):
    win, asked = fresh
    assert not models.is_ready(win.model.currentData())
    assert win.dl_btn.isVisibleTo(win) and "Download this AI model" in win.dl_btn.text()
    win.add_paths([make_pic(tmp_path)])
    wait(app, lambda: asked)                                     # the "download now?" question is asked after the click is handled
    assert len(win.jobs) == 1 and win.jobs[0].state == "waiting"
    assert "Download this AI model" in win.canvas.message
    assert win.finder is None and win.downloader is None


def test_many_formats_can_be_added_without_a_model(fresh, app, tmp_path):
    win, _ = fresh
    from skimage import data
    paths_ = []
    for name, mode in (("a.png", "RGBA"), ("b.jpg", "RGB"), ("c.webp", "RGB"), ("d.bmp", "L"), ("e.png", "P"), ("f.gif", "P")):
        p = tmp_path / name
        im = Image.fromarray(data.astronaut()).convert(mode)
        im.save(p)
        paths_.append(str(p))
    win.add_paths(paths_)
    app.processEvents()
    assert len(win.jobs) == 6 and win.files.count() == 6
    assert win.files.currentRow() == 0


def test_download_button_then_cutting_works(fresh, app, tmp_path):
    win, _ = fresh
    win.model.setCurrentIndex(win.model.findData("fast"))
    win.add_paths([make_pic(tmp_path)])
    app.processEvents()
    assert "Download this AI model (5 MB)" in win.dl_btn.text()
    win.dl_btn.click()
    assert win.downloader is not None and win.dl_btn.text() == "Stop the download"
    assert wait(app, lambda: win.downloader is None, 120)
    assert models.is_ready("fast")
    assert not win.dl_btn.isVisibleTo(win)
    assert wait(app, lambda: win.jobs[0].state == "ready" and win.finder is None, 120)


def test_models_window_lists_and_downloads(fresh, app, tmp_path):
    win, _ = fresh
    d = ui.ModelsDialog(win)
    assert set(d.rows) == {m.key for m in models.MODELS}
    assert all(btn.isEnabled() for _s, btn in d.rows.values())
    d.rows["fast"][1].click()
    assert win.downloader is not None
    d.refresh()
    assert d.stop.isEnabled() and not d.rows["fast"][1].isEnabled()
    assert wait(app, lambda: win.downloader is None, 120)
    d.refresh()
    assert d.rows["fast"][0].text().startswith("Downloaded") and not d.rows["fast"][1].isEnabled()
    d.timer.stop()


def test_stop_download_keeps_partial_file(fresh, app):
    win, _ = fresh
    win.model.setCurrentIndex(win.model.findData("standard"))
    win.dl_btn.click()
    assert wait(app, lambda: models.path_of("standard").with_name("silueta.onnx.part").exists(), 60)
    win.dl_btn.click()                                           # now says "Stop the download"
    assert wait(app, lambda: win.downloader is None, 30)
    assert not models.is_ready("standard") and win.dl_btn.isVisibleTo(win)


def test_errors_are_logged_not_fatal(tmp_path, monkeypatch, app):
    monkeypatch.setenv("CLEARCUT_HOME", str(tmp_path / "h"))
    import sys
    old = sys.excepthook
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    try:
        log = ui.install_crash_log()
        sys.excepthook(ValueError, ValueError("boom"), None)
        assert "boom" in log.read_text(encoding="utf-8")
    finally:
        sys.excepthook = old
