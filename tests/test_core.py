import hashlib
import http.server
import os
import sys
import threading

import cv2
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from clearcut import compose, engine, imageio, models, refine  # noqa: E402

needs_good = pytest.mark.skipif(not models.is_ready("good"), reason="the 'good' model is not downloaded (set CLEARCUT_HOME)")
needs_fast = pytest.mark.skipif(not models.is_ready("fast"), reason="the 'fast' model is not downloaded (set CLEARCUT_HOME)")


def disk(h=100, w=100, r=30, soft=0):
    yy, xx = np.indices((h, w))
    d = np.hypot(yy - h / 2, xx - w / 2)
    a = np.clip((r - d) / max(soft, 1e-6) + 0.5, 0, 1) if soft else (d < r).astype(np.float32)
    return a.astype(np.float32)


# ------------------------------------------------------------------ refine
def test_adjust_shift_shrinks_and_grows():
    a = disk()
    assert refine.adjust_alpha(a, 0, -4).sum() < a.sum() < refine.adjust_alpha(a, 0, 4).sum()
    assert np.array_equal(refine.adjust_alpha(a, 0, 0), a)


def test_adjust_feather_softens():
    a = disk()
    soft = refine.adjust_alpha(a, 0, 0, 3)
    assert ((soft > 0.05) & (soft < 0.95)).sum() > ((a > 0.05) & (a < 0.95)).sum() + 50
    assert soft.min() >= 0 and soft.max() <= 1


def test_adjust_strictness_crisper_and_softer():
    a = disk(soft=6)
    mid = lambda x: int(((x > 0.05) & (x < 0.95)).sum())
    assert mid(refine.adjust_alpha(a, 0.8)) < mid(a)
    assert refine.adjust_alpha(a, -0.8).mean() < a.mean()          # softer = more of the edge turns transparent


def test_foreground_estimation_removes_background_colour():
    """A red disk with a soft edge over green: the old background must not stay in the edge pixels."""
    alpha = disk(soft=8)
    red, green = np.array([200, 30, 30]), np.array([30, 200, 30])
    rgb = (red * alpha[..., None] + green * (1 - alpha[..., None])).astype(np.uint8)
    fg = refine.estimate_foreground(rgb, alpha) * 255
    edge = (alpha > 0.3) & (alpha < 0.7)
    plain_error = np.abs(rgb[edge].astype(float) - red).mean()
    fixed_error = np.abs(fg[edge] - red).mean()
    assert fixed_error < plain_error * 0.5


# ------------------------------------------------------------------ compose
def test_composite_exact_for_hard_alpha():
    rgb = np.random.randint(0, 255, (50, 60, 3), np.uint8)
    alpha = np.zeros((50, 60), np.float32)
    alpha[10:40, 10:50] = 1
    bg = np.full((50, 60, 3), (10, 200, 30), np.uint8)
    out = compose.composite(rgb, alpha, bg, fix_edges=False)
    assert np.array_equal(out[20:30, 20:30], rgb[20:30, 20:30]) and tuple(out[0, 0]) == (10, 200, 30)


def test_backgrounds():
    rgb = np.random.randint(0, 255, (40, 80, 3), np.uint8)
    assert tuple(compose.make_background("color", rgb.shape, color=(1, 2, 3))[5, 5]) == (1, 2, 3)
    blurred = compose.make_background("blur", rgb.shape, rgb, blur=30)
    assert blurred.shape == rgb.shape and blurred.std() < rgb.std()
    pic = np.zeros((300, 100, 3), np.uint8)
    pic[:150] = 255
    fill = compose.make_background("image", (40, 80, 3), image=pic)
    assert fill.shape == (40, 80, 3)                                  # any picture is cropped to fit
    assert compose.make_background("image", (40, 80, 3), image=None).shape == (40, 80, 3)


def test_shadow_only_darkens_and_stays_near_subject():
    alpha = disk(200, 200, 30)
    sh = compose.shadow_layer(alpha, 0.5, blur=10, dy=20)
    assert sh.max() <= 0.5 + 1e-6 and sh[132, 100] > sh[68, 100] + 0.05      # lower than the subject, not above it
    bg = np.full((200, 200, 3), 200, np.uint8)
    out = compose.composite(np.zeros((200, 200, 3), np.uint8), alpha, bg, shadow=0.5)
    assert out[132, 100].mean() < 200 and out[5, 5].mean() == 200


def test_crop_and_box():
    alpha = np.zeros((100, 120), np.float32)
    alpha[20:50, 30:90] = 1
    assert compose.subject_box(alpha) == (30, 20, 90, 50)
    assert compose.subject_box(alpha, margin=5) == (25, 15, 95, 55)
    assert compose.subject_box(np.zeros((5, 5), np.float32)) is None
    rgba = compose.cutout_rgba(np.zeros((100, 120, 3), np.uint8), alpha, fix_edges=False)
    assert compose.crop_to_subject(rgba).shape == (30, 60, 4)


def test_checkerboard_alternates():
    c = compose.checkerboard(24, 24, cell=12)
    assert c[0, 0].tolist() != c[0, 12].tolist() and c[0, 0].tolist() == c[12, 12].tolist()


# ------------------------------------------------------------------ pictures in and out
def test_load_applies_camera_rotation_and_flattens_transparency(tmp_path):
    im = Image.new("RGB", (40, 20), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6                                                   # "rotate 90 degrees"
    im.save(tmp_path / "rot.jpg", exif=exif)
    assert imageio.load(tmp_path / "rot.jpg").shape[:2] == (40, 20)
    rgba = Image.new("RGBA", (10, 10), (0, 0, 255, 0))
    rgba.save(tmp_path / "t.png")
    assert tuple(imageio.load(tmp_path / "t.png")[0, 0]) == (255, 255, 255)   # transparent -> white


def test_save_formats(tmp_path):
    rgba = np.zeros((20, 20, 4), np.uint8)
    rgba[5:15, 5:15] = (200, 10, 10, 255)
    for ext in ("png", "webp"):
        imageio.save(rgba, tmp_path / f"a.{ext}")
        back = np.asarray(Image.open(tmp_path / f"a.{ext}").convert("RGBA"))
        assert back[0, 0, 3] == 0 and back[10, 10, 3] == 255
    imageio.save(rgba, tmp_path / "a.jpg")
    assert Image.open(tmp_path / "a.jpg").mode == "RGB"
    assert imageio.is_image("x.JPG") and not imageio.is_image("x.mp4")


# ------------------------------------------------------------------ model download (against a local pretend GitHub)
DATA = os.urandom(900_000)


class Hub(http.server.BaseHTTPRequestHandler):
    drop = None

    def log_message(self, *a):
        pass

    def do_GET(self):
        if not self.path.endswith("tiny.onnx"):
            self.send_error(404)
            return
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(DATA) - start))
        self.end_headers()
        chunk = DATA[start:]
        self.wfile.write(chunk[:Hub.drop] if Hub.drop else chunk)


@pytest.fixture()
def hub(monkeypatch):
    fake = models.Model("tiny", "t", "t", "tiny.onnx", len(DATA), hashlib.sha256(DATA).hexdigest(), 320, "max",
                        (0, 0, 0), (1, 1, 1), "minmax", "test")
    monkeypatch.setitem(models.BY_KEY, "tiny", fake)
    Hub.drop = None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_download_verifies_and_reports_progress(hub, tmp_path):
    seen = []
    assert not models.is_ready("tiny", tmp_path)
    models.download("tiny", progress=lambda d, t: seen.append(d), root=tmp_path, base=hub)
    assert models.is_ready("tiny", tmp_path) and seen[-1] == len(DATA) and seen == sorted(seen)
    assert models.download("tiny", root=tmp_path, base=hub) == models.path_of("tiny", tmp_path)   # second time: nothing to do


def test_download_cancel_then_resume(hub, tmp_path):
    n = {"calls": 0}

    def stop():
        n["calls"] += 1
        return n["calls"] > 2
    with pytest.raises(models.Cancelled):
        models.download("tiny", cancelled=stop, root=tmp_path, base=hub)
    part = models.path_of("tiny", tmp_path).with_name("tiny.onnx.part")
    assert part.exists() and 0 < part.stat().st_size < len(DATA)
    models.download("tiny", root=tmp_path, base=hub)
    assert models.is_ready("tiny", tmp_path) and models.path_of("tiny", tmp_path).read_bytes() == DATA


def test_download_rejects_damaged_file(hub, tmp_path, monkeypatch):
    bad = models.Model("tiny", "t", "t", "tiny.onnx", len(DATA), "0" * 64, 320, "max", (0, 0, 0), (1, 1, 1), "minmax", "test")
    monkeypatch.setitem(models.BY_KEY, "tiny", bad)
    with pytest.raises(RuntimeError, match="damaged"):
        models.download("tiny", root=tmp_path, base=hub)
    assert not models.is_ready("tiny", tmp_path) and not list(tmp_path.glob("*.part"))


def test_download_unreachable_server_message(tmp_path, hub):
    with pytest.raises(RuntimeError, match="Check your internet"):
        models.download("tiny", root=tmp_path, base="http://127.0.0.1:1")


def test_model_table_is_consistent():
    assert models.DEFAULT in models.BY_KEY and len({m.key for m in models.MODELS}) == len(models.MODELS)
    for m in models.MODELS:
        assert len(m.sha256) == 64 and m.size > 1_000_000 and m.input_size in (320, 1024)


# ------------------------------------------------------------------ edits and the engine
def test_edits_paint_undo_and_precedence():
    e = engine.Edits((50, 50))
    assert not e
    e.snapshot()
    e.paint("keep", [(10, 10), (40, 10)], 3)
    assert e and e.keep[10, 25] == 255 and e.erase[10, 25] == 0
    e.snapshot()
    e.paint("erase", [(25, 10)], 4)                                     # erase over keep: the newest brush wins
    assert e.erase[10, 25] == 255 and e.keep[10, 25] == 0
    assert e.undo() and e.keep[10, 25] == 255 and e.erase[10, 25] == 0
    assert e.undo() and not e
    assert not e.undo()


def test_finish_alpha_applies_touchups():
    alpha = np.zeros((60, 60), np.float32)
    alpha[20:40, 20:40] = 1
    s = engine.Settings(strictness=0)
    e = engine.Edits(alpha.shape)
    e.paint("keep", [(5, 5)], 3)
    e.paint("erase", [(30, 30)], 3)
    out = engine.finish_alpha(alpha, s, e)
    assert out[5, 5] > 0.9 and out[30, 30] < 0.1 and out[22, 22] > 0.9 and out[55, 5] < 0.01
    big = engine.finish_alpha(cv2.resize(alpha, (120, 120)), s, e)         # touch-ups made at preview size work on the full picture
    assert big[10, 10] > 0.8 and big[60, 60] < 0.2


def test_output_path_never_overwrites(tmp_path):
    src = tmp_path / "My Photo.jpg"
    src.write_bytes(b"x")
    first = engine.output_path(str(src))
    assert os.path.basename(first) == "My Photo_cutout.png"
    open(first, "w").close()
    assert os.path.basename(engine.output_path(str(src))) == "My Photo_cutout (2).png"
    assert engine.output_path(str(src), str(tmp_path / "out"), "webp").endswith("My Photo_cutout.webp")


def test_render_modes():
    rgb = np.random.randint(0, 255, (80, 100, 3), np.uint8)
    alpha = disk(80, 100, 20)
    s = engine.Settings(fix_edges=False)
    assert engine.render(rgb, alpha, s).shape == (80, 100, 4)
    s.crop = True
    assert engine.render(rgb, alpha, s).shape[:2] == (39, 39)
    s = engine.Settings(background="color", color=(1, 2, 3), fix_edges=False)
    out = engine.render(rgb, alpha, s)
    assert out.shape == (80, 100, 3) and tuple(out[0, 0]) == (1, 2, 3)
    s = engine.Settings(background="transparent", shadow=0.5, fix_edges=False)
    out = engine.render(rgb, alpha, s)
    assert out[0, 0, 3] == 0 and out[50, 50, 3] > 0 and out[40, 50, 3] == 255      # shadow is partly transparent, subject is solid


# ------------------------------------------------------------------ with the real AI (skipped when no model is downloaded)
def _image(name):
    from skimage import data
    return getattr(data, name)()


@needs_good
def test_real_model_finds_the_coffee_cup(tmp_path):
    img = _image("coffee")
    a = engine.find_subject(img, engine.Settings(model="good"))
    assert a.shape == img.shape[:2] and a.dtype == np.float32
    assert a[200, 230] > 0.9                                            # the cup
    assert a[5, 5] < 0.1 and a[395, 595] < 0.1 and a[5, 590] < 0.1      # the table corners
    assert 0.15 < a.mean() < 0.6


@needs_good
def test_real_model_cuts_out_a_person_and_saves_files(tmp_path):
    src = tmp_path / "astro.png"
    Image.fromarray(_image("astronaut")).save(src)
    written = engine.process_file(str(src), engine.Settings(model="good", crop=True), str(tmp_path / "out"), "png", True)
    cut = np.asarray(Image.open(written[0]))
    mask = np.asarray(Image.open(written[1]).convert("L"))
    assert cut.shape[2] == 4 and cut.shape[0] <= 512 and mask.shape == (512, 512)
    assert mask[150, 256] > 230 and mask[5, 5] < 25                    # her face is kept, the corner is gone
    assert (cut[..., 3] == 0).any() and (cut[..., 3] == 255).any()


@needs_fast
def test_real_model_runs_and_is_repeatable():
    img = _image("chelsea")
    a1 = engine.find_subject(img, engine.Settings(model="fast"))
    a2 = engine.find_subject(img, engine.Settings(model="fast"))
    assert np.allclose(a1, a2) and a1.mean() > 0.3                      # a cat's face fills much of the picture


@needs_good
def test_cli_cut_and_unknown_option(tmp_path, capsys):
    from clearcut import cli
    src = tmp_path / "cup.jpg"
    Image.fromarray(_image("coffee")).save(src)
    assert cli.main(["cut", str(src), "-o", str(tmp_path), "--bg", "color:#00ff00", "-f", "jpg"]) == 0
    out = np.asarray(Image.open(tmp_path / "cup_cutout.jpg"))
    assert out[5, 5, 1] > 200 and out[5, 5, 0] < 60                     # green background where the table was
    assert cli.main(["cut", str(src), "--bg", "purple"]) == 2
    assert cli.main(["cut", str(tmp_path / "missing.jpg"), "-o", str(tmp_path)]) == 1


# ------------------------------------------------------------------ the improvements for the smaller models
def test_two_part_model_downloads_both_and_reports_one_progress(hub, tmp_path, monkeypatch):
    helper = models.Model("helper", "h", "h", "helper_tiny.onnx", len(DATA), hashlib.sha256(DATA).hexdigest(), 320, "max",
                          (0, 0, 0), (1, 1, 1), "minmax", "test")
    main = models.Model("twin", "t", "t", "twin_tiny.onnx", len(DATA), hashlib.sha256(DATA).hexdigest(), 320, "max",
                        (0, 0, 0), (1, 1, 1), "minmax", "test", extra="helper")
    monkeypatch.setitem(models.BY_KEY, "helper", helper)
    monkeypatch.setitem(models.BY_KEY, "twin", main)
    assert models.parts("twin") == ["helper", "twin"] and models.total_size("twin") == 2 * len(DATA)
    seen = []
    models.download("twin", progress=lambda d, t: seen.append((d, t)), root=tmp_path, base=hub)
    assert models.is_ready("twin", tmp_path) and models.is_ready("helper", tmp_path)
    assert seen[-1] == (2 * len(DATA), 2 * len(DATA)) and [d for d, _ in seen] == sorted(d for d, _ in seen)
    assert models.missing_size("twin", tmp_path) == 0


def test_people_needs_both_files():
    p = models.BY_KEY["people"]
    assert p.extra == "_people_finder" and models.parts("people") == ["_people_finder", "people"]
    assert "_people_finder" not in [m.key for m in models.MODELS]
    assert models.path_of("people").name == models.path_of("good").name        # shares the 'Good' file: no second copy


def test_clean_mask_fills_small_holes_and_removes_specks_but_keeps_real_gaps():
    from clearcut import refine
    a = np.zeros((200, 200), np.float32)
    a[40:160, 40:160] = 1
    a[90:94, 90:94] = 0                       # a small hole inside the subject
    a[10:13, 10:13] = 1                       # a speck far away
    a[40:160, 98:102] = 0                     # a gap that cuts through to the outside (not a hole)
    out = refine.clean_mask(a)
    assert out[91, 91] == 1 and out[11, 11] == 0 and out[100, 100] == 0 and out[100, 60] == 1


def test_sharpen_to_picture_snaps_a_blurry_edge_to_the_real_edge():
    from clearcut import refine
    rgb = np.zeros((600, 600, 3), np.uint8)
    rgb[:, 300:] = 255                                             # real edge at x = 300
    blurry = cv2.GaussianBlur((rgb[..., 0] > 0).astype(np.float32), (0, 0), 2.5)   # about what a 320 px AI gives for this size
    sharp = refine.sharpen_to_picture(rgb, blurry, 1.0)
    width = lambda a: int(((a > 0.1) & (a < 0.9))[300].sum())
    assert width(sharp) < width(blurry) / 2 and sharp[300, 250] < 0.05 and sharp[300, 350] > 0.95


@pytest.mark.skipif(not (models.is_ready("standard") and models.is_ready("fast")), reason="models not downloaded")
def test_smaller_models_have_no_holes_in_a_solid_object():
    from skimage import data
    rgb = cv2.resize(data.astronaut(), (384, 384))
    for key in ("fast", "standard"):
        a = engine.find_subject(rgb, engine.Settings(model=key))
        solid = (a > 0.5).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(1 - solid, connectivity=4)
        holes = [st[i, cv2.CC_STAT_AREA] for i in range(1, n)
                 if not (st[i, 0] == 0 or st[i, 1] == 0 or st[i, 0] + st[i, 2] >= 384 or st[i, 1] + st[i, 3] >= 384)]
        assert all(h > 0.004 * 384 * 384 for h in holes), (key, holes)


@pytest.mark.skipif(not models.is_ready("people"), reason="people model not downloaded")
def test_people_model_keeps_whole_objects_and_falls_back_to_good_without_people():
    from skimage import data
    rgb = cv2.resize(data.astronaut(), (384, 384))
    a = engine.find_subject(rgb, engine.Settings(model="people"))
    assert 0.25 < (a > 0.5).mean() < 0.95
    flat = np.full((200, 200, 3), 128, np.uint8)
    flat[60:140, 60:140] = (200, 30, 30)
    b = engine.find_subject(flat, engine.Settings(model="people"))
    g = engine.find_subject(flat, engine.Settings(model="good"))
    assert abs(float((b > 0.5).mean()) - float((g > 0.5).mean())) < 0.25     # no person found: behaves like 'Good'
