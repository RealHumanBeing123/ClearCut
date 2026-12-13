"""The ClearCut window."""
import faulthandler
import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSettings, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (QAction, QColor, QDesktopServices, QIcon, QImage, QKeySequence, QPainter, QPainterPath, QPen,
                           QPixmap)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QColorDialog, QComboBox, QDialog, QFileDialog,
                               QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QProgressBar, QPushButton, QRadioButton, QScrollArea, QSlider, QVBoxLayout, QWidget)

from . import __version__, compose, engine, imageio, models, paths, theme

ORG = "ClearCut"
WORK_SIDE = 1800                      # the preview is made from a copy at most this many pixels on the long side
MARK = {"waiting": "•", "working": "▶", "ready": "✓", "failed": "✗"}


@dataclass
class Job:
    path: str
    state: str = "waiting"
    error: str = ""
    rgb: np.ndarray = None            # the picture at preview size
    alpha: np.ndarray = None          # the AI's answer at preview size
    edits: engine.Edits = None
    saved: list = field(default_factory=list)
    model: str = ""


def to_qimage(arr):
    arr = np.array(arr, dtype=np.uint8, order="C", copy=True)      # our own writable copy (never a read-only view)
    h, w, c = arr.shape
    return QImage(arr.data, w, h, w * c, QImage.Format_RGB888 if c == 3 else QImage.Format_RGBA8888).copy()


def thumb_icon(rgb, side=56):
    h, w = rgb.shape[:2]
    s = side / max(h, w)
    try:
        small = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        return QIcon(QPixmap.fromImage(to_qimage(small)))
    except Exception:
        return QIcon()                                            # a missing thumbnail must never stop a picture from being added


# ---------------------------------------------------------------- background jobs
class Downloader(QThread):
    progress = Signal(object, object)
    ok = Signal()
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, key):
        super().__init__()
        self.key, self._cancel = key, False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            models.download(self.key, progress=lambda d, t: self.progress.emit(d, t), cancelled=lambda: self._cancel)
            self.ok.emit()
        except models.Cancelled:
            self.stopped.emit()
        except Exception as e:
            self.failed.emit(str(e))


class FindWorker(QThread):
    """Asks the AI about each picture (one after another)."""
    started_one = Signal(int)
    done = Signal(int, object, object)
    failed = Signal(int, str)

    def __init__(self, work, key):
        super().__init__()
        self.work, self.key, self._cancel = work, key, False   # work = [(index, path)]

    def cancel(self):
        self._cancel = True

    def run(self):
        for i, path in self.work:
            if self._cancel:
                return
            self.started_one.emit(i)
            try:
                rgb = imageio.load(path)
                h, w = rgb.shape[:2]
                if max(h, w) > WORK_SIDE:
                    s = WORK_SIDE / max(h, w)
                    rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                alpha = engine.find_subject(rgb, engine.Settings(model=self.key))
                self.done.emit(i, rgb, alpha)
            except MemoryError:
                self.failed.emit(i, "Not enough memory for this picture. Try the 'Fast' model.")
            except Exception as e:
                self.failed.emit(i, f"Could not process this picture: {e}")


class SaveWorker(QThread):
    progress = Signal(int, int)
    one = Signal(int, object)
    failed = Signal(int, str)

    def __init__(self, work, settings, folder, fmt, mask):
        super().__init__()
        self.work, self.settings, self.folder, self.fmt, self.mask = work, settings, folder, fmt, mask
        self._cancel = False                           # work = [(index, path, alpha_or_None, edits_or_None)]

    def cancel(self):
        self._cancel = True

    def run(self):
        for n, (i, path, alpha_small, edits) in enumerate(self.work):
            if self._cancel:
                return
            self.progress.emit(n, len(self.work))
            try:
                alpha_ai = None
                if alpha_small is not None:            # already found: enlarge the answer to the full picture
                    h, w = imageio.load(path).shape[:2]
                    alpha_ai = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
                self.one.emit(i, engine.process_file(path, self.settings, self.folder, self.fmt, self.mask, edits, alpha_ai))
            except Exception as e:
                self.failed.emit(i, str(e))
        self.progress.emit(len(self.work), len(self.work))


# ---------------------------------------------------------------- the picture area
class Canvas(QWidget):
    stroke_done = Signal(object)          # list of (x, y) in picture pixels

    def __init__(self):
        super().__init__()
        self.image = None                 # QImage being shown
        self.scale, self.offset = 1.0, QPointF(0, 0)
        self.tool = "hand"                # hand / keep / erase
        self.radius = 24                  # brush radius on the screen
        self.stroke = []
        self._pan_from = None
        self.mouse = None
        self.setMouseTracking(True)
        self.setMinimumSize(420, 320)
        self.message = "Add pictures to begin."

    def set_image(self, arr, keep_view=True):
        first = self.image is None or not keep_view or (arr.shape[1], arr.shape[0]) != (self.image.width(), self.image.height())
        self.image = to_qimage(arr) if arr is not None else None
        if first:
            self.fit()
        self.update()

    def fit(self):
        if self.image is None:
            return
        self.scale = min(self.width() / self.image.width(), self.height() / self.image.height()) * 0.97
        self.offset = QPointF((self.width() - self.image.width() * self.scale) / 2, (self.height() - self.image.height() * self.scale) / 2)
        self.update()

    def to_image(self, p):
        return QPointF((p.x() - self.offset.x()) / self.scale, (p.y() - self.offset.y()) / self.scale)

    def resizeEvent(self, e):
        if self.image is not None and self.scale == 0:
            self.fit()

    def set_tool(self, tool):
        self.tool = tool
        self.setCursor(Qt.OpenHandCursor if tool == "hand" else Qt.CrossCursor)
        self.update()

    def wheelEvent(self, e):
        if self.image is None:
            return
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        p = e.position()
        new = min(max(self.scale * f, 0.05), 40)
        f = new / self.scale
        self.offset = QPointF(p.x() - (p.x() - self.offset.x()) * f, p.y() - (p.y() - self.offset.y()) * f)
        self.scale = new
        self.update()

    def mousePressEvent(self, e):
        if self.image is None:
            return
        if e.button() in (Qt.MiddleButton, Qt.RightButton) or (e.button() == Qt.LeftButton and self.tool == "hand"):
            self._pan_from = (e.position(), QPointF(self.offset))
            self.setCursor(Qt.ClosedHandCursor)
        elif e.button() == Qt.LeftButton:
            self.stroke = [self.to_image(e.position())]
            self.update()

    def mouseMoveEvent(self, e):
        self.mouse = e.position()
        if self._pan_from:
            start, off = self._pan_from
            d = e.position() - start
            self.offset = QPointF(off.x() + d.x(), off.y() + d.y())
        elif self.stroke:
            self.stroke.append(self.to_image(e.position()))
        self.update()

    def mouseReleaseEvent(self, e):
        if self._pan_from:
            self._pan_from = None
            self.setCursor(Qt.OpenHandCursor if self.tool == "hand" else Qt.CrossCursor)
        elif self.stroke:
            pts = [(p.x(), p.y()) for p in self.stroke]
            self.stroke = []
            self.stroke_done.emit(pts)
        self.update()

    def leaveEvent(self, e):
        self.mouse = None
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), self.palette().alternateBase())
        if self.image is None:
            p.setPen(self.palette().text().color())
            p.drawText(self.rect(), Qt.AlignCenter, self.message)
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.scale < 1.0)
        p.drawImage(QRectF(self.offset.x(), self.offset.y(), self.image.width() * self.scale, self.image.height() * self.scale), self.image)
        colour = QColor(40, 200, 90) if self.tool == "keep" else QColor(230, 60, 60)
        if self.stroke:                                            # the stroke being drawn right now
            path = QPainterPath()
            pts = [QPointF(q.x() * self.scale + self.offset.x(), q.y() * self.scale + self.offset.y()) for q in self.stroke]
            path.moveTo(pts[0])
            for q in pts[1:]:
                path.lineTo(q)
            pen = QPen(QColor(colour.red(), colour.green(), colour.blue(), 110), self.radius * 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            p.setPen(pen)
            p.drawPath(path)
            if len(pts) == 1:
                p.drawPoint(pts[0])
        if self.mouse is not None and self.tool != "hand":         # brush outline
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(colour, 2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(self.mouse, self.radius, self.radius)


class ModelsDialog(QDialog):
    """Lists every AI model: is it downloaded, and a button to download it."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("AI models")
        self.setMinimumWidth(560)
        lay = QVBoxLayout(self)
        intro = QLabel("ClearCut needs one AI model to find the subject of a picture. Download the one you want once; after that "
                       "ClearCut works without internet. A stopped download continues where it stopped.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.rows = {}
        for m in models.MODELS:
            row = QHBoxLayout()
            name = QLabel(f"<b>{m.label.split(' - ')[0]}</b><br><span style='color:gray'>{m.note}</span>")
            name.setWordWrap(True)
            status = QLabel()
            status.setMinimumWidth(110)
            btn = QPushButton("Download")
            btn.clicked.connect(lambda _=False, k=m.key: self.win.download_model(k))
            row.addWidget(name, 1)
            row.addWidget(status)
            row.addWidget(btn)
            lay.addLayout(row)
            self.rows[m.key] = (status, btn)
        self.progress = QLabel("")
        lay.addWidget(self.progress)
        bottom = QHBoxLayout()
        self.stop = QPushButton("Stop download")
        self.stop.clicked.connect(self.win.cancel_download)
        folder = QPushButton("Open the models folder")
        folder.clicked.connect(self.win.open_models)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        for b in (self.stop, folder):
            bottom.addWidget(b)
        bottom.addStretch()
        bottom.addWidget(close)
        lay.addLayout(bottom)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(400)
        self.refresh()

    def refresh(self):
        busy = self.win.downloader is not None
        for key, (status, btn) in self.rows.items():
            ready = models.is_ready(key)
            part = next((q for q in (models.path_of(k).with_name(models.BY_KEY[k].file + ".part") for k in models.parts(key)) if q.exists()), None)
            status.setText("Downloaded ✓" if ready else ("Half downloaded" if part else "Not downloaded"))
            btn.setText("Downloaded" if ready else ("Continue" if part else f"Download ({models.missing_size(key) / 1e6:.0f} MB)"))
            btn.setEnabled(not ready and not busy)
        self.stop.setEnabled(busy)
        self.progress.setText(self.win.status.text() if busy else "")


# ---------------------------------------------------------------- the window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"ClearCut {__version__}")
        self.resize(1280, 820)
        self.setAcceptDrops(True)
        self.settings = QSettings(ORG, ORG)
        self.jobs = []
        self.current = None
        self.finder = None
        self.downloader = None
        self.saver = None
        self.bg_color = (255, 255, 255)
        self.bg_image_path = ""
        self.bg_image = None
        self.out_dir = ""
        self._built = False

        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)

        # ---------- left panel (scrolls if the window is small)
        panel = QWidget()
        left = QVBoxLayout(panel)
        left.setContentsMargins(0, 0, 6, 0)
        left.addWidget(QLabel("<b>1. Pictures</b>"))
        self.files = QListWidget()
        self.files.setIconSize(QPixmap(56, 56).size())
        self.files.setSelectionMode(QAbstractItemView.SingleSelection)
        self.files.setMinimumHeight(150)
        self.files.currentRowChanged.connect(self.select_job)
        left.addWidget(self.files, 1)
        row = QHBoxLayout()
        self.add_btn = QPushButton("Add pictures...")
        self.add_btn.clicked.connect(self.add_dialog)
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.clicked.connect(self.remove_selected)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear_all)
        for b in (self.add_btn, self.remove_btn, self.clear_btn):
            row.addWidget(b)
        left.addLayout(row)

        left.addWidget(QLabel("<b>2. Cut-out</b>"))
        box = QGroupBox()
        v = QVBoxLayout(box)
        self.model = QComboBox()
        for m in models.MODELS:
            self.model.addItem(m.label, m.key)
        self.model.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.model.setMinimumContentsLength(14)
        self.model.currentIndexChanged.connect(self.model_picked)
        self.model_note = QLabel()
        self.model_note.setWordWrap(True)
        self.model_note.setStyleSheet("color: gray;")
        v.addWidget(self._labeled("AI model", self.model))
        v.addWidget(self.model_note)
        self.dl_btn = QPushButton()
        self.dl_btn.setToolTip("Downloads the selected AI model once. After that ClearCut works without internet.")
        self.dl_btn.clicked.connect(self.download_clicked)
        v.addWidget(self.dl_btn)
        self.crisp = self._slider(v, "Edge crispness", -100, 100, 30, "Softer edge  <->  crisper edge")
        self.shift = self._slider(v, "Shrink / grow edge", -20, 20, 0, "Negative removes a thin outline of the old background")
        self.soft = self._slider(v, "Edge softness", 0, 20, 0, "Blurs the edge a little for a natural look")
        self.fix = QCheckBox("Clean edge colours (no leftover halo)")
        self.fix.setChecked(True)
        self.fix.toggled.connect(self.changed)
        v.addWidget(self.fix)
        left.addWidget(box)

        left.addWidget(QLabel("<b>3. Background</b>"))
        bbox = QGroupBox()
        bv = QVBoxLayout(bbox)
        self.bg_group = QButtonGroup(self)
        self.bg_buttons = {}
        for key, text in (("transparent", "Transparent"), ("color", "A colour"), ("blur", "The original, blurred"),
                          ("image", "My own picture")):
            rb = QRadioButton(text)
            self.bg_buttons[key] = rb
            self.bg_group.addButton(rb)
            rb.toggled.connect(self.changed)
            bv.addWidget(rb)
        self.bg_buttons["transparent"].setChecked(True)
        pick = QHBoxLayout()
        self.color_btn = QPushButton("Choose colour...")
        self.color_btn.clicked.connect(self.choose_color)
        self.image_btn = QPushButton("Choose picture...")
        self.image_btn.clicked.connect(self.choose_bg_image)
        self.swatch = QLabel()
        self.swatch.setFixedSize(26, 26)
        pick.addWidget(self.swatch)
        pick.addWidget(self.color_btn)
        pick.addWidget(self.image_btn)
        bv.addLayout(pick)
        self.shadow = self._slider(bv, "Shadow", 0, 100, 0, "A soft shadow under the subject (best on a colour or picture)")
        self.crop = QCheckBox("Trim empty space around the subject when saving")
        bv.addWidget(self.crop)
        left.addWidget(bbox)

        left.addWidget(QLabel("<b>4. Save</b>"))
        sbox = QGroupBox()
        sv = QVBoxLayout(sbox)
        self.fmt = QComboBox()
        for key, text in imageio.FORMATS.items():
            self.fmt.addItem(text, key)
        sv.addWidget(self._labeled("Format", self.fmt))
        self.where_same = QRadioButton("Next to each original picture")
        self.where_same.setChecked(True)
        self.where_dir = QRadioButton("In a folder I choose")
        self.dir_btn = QPushButton("Choose folder...")
        self.dir_btn.clicked.connect(self.choose_folder)
        d = QHBoxLayout()
        d.addWidget(self.where_dir)
        d.addWidget(self.dir_btn)
        sv.addWidget(self.where_same)
        sv.addLayout(d)
        self.mask = QCheckBox("Also save the black-and-white mask")
        sv.addWidget(self.mask)
        sb = QHBoxLayout()
        self.save_one = QPushButton("Save this picture")
        self.save_one.clicked.connect(lambda: self.save([self.current]))
        self.save_all = QPushButton("Save all")
        self.save_all.clicked.connect(lambda: self.save(list(range(len(self.jobs)))))
        f = self.save_all.font()
        f.setBold(True)
        self.save_all.setFont(f)
        sb.addWidget(self.save_one)
        sb.addWidget(self.save_all)
        sv.addLayout(sb)
        left.addWidget(sbox)
        left.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(410)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.NoFrame)
        outer.addWidget(scroll)

        # ---------- right: the picture
        right = QVBoxLayout()
        outer.addLayout(right, 1)
        bar = QHBoxLayout()
        self.view_group = QButtonGroup(self)
        self.views = {}
        for key, text in (("result", "Result"), ("original", "Original"), ("mask", "Mask")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.clicked.connect(self.refresh_view)
            self.view_group.addButton(b)
            self.views[key] = b
            bar.addWidget(b)
        self.views["result"].setChecked(True)
        bar.addSpacing(16)
        self.tool_group = QButtonGroup(self)
        self.tools = {}
        for key, text, tip in (("hand", "Move", "Drag to move the picture. The mouse wheel zooms. (Right or middle mouse button always moves.)"),
                               ("keep", "Keep (green)", "Paint over parts that were cut away by mistake"),
                               ("erase", "Erase (red)", "Paint over parts of the old background that are still there")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, k=key: self.canvas.set_tool(k))
            self.tool_group.addButton(b)
            self.tools[key] = b
            bar.addWidget(b)
        self.tools["hand"].setChecked(True)
        bar.addWidget(QLabel("Brush"))
        self.brush = QSlider(Qt.Horizontal)
        self.brush.setRange(4, 120)
        self.brush.setValue(24)
        self.brush.setMinimumWidth(90)
        self.brush.setMaximumWidth(140)
        self.brush.valueChanged.connect(lambda v: (setattr(self.canvas, "radius", v), self.canvas.update()))
        bar.addWidget(self.brush)
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.clicked.connect(self.undo)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setToolTip("Remove all Keep / Erase touch-ups from this picture")
        self.reset_btn.clicked.connect(self.reset_edits)
        self.fit_btn = QPushButton("Fit")
        self.fit_btn.clicked.connect(lambda: self.canvas.fit())
        for b in (self.undo_btn, self.reset_btn, self.fit_btn):
            bar.addWidget(b)
        bar.addStretch()
        right.addLayout(bar)
        self.canvas = Canvas()
        self.canvas.stroke_done.connect(self.on_stroke)
        right.addWidget(self.canvas, 1)
        self.hint = QLabel("")
        self.hint.setStyleSheet("color: gray;")
        right.addWidget(self.hint)

        # ---------- status bar and menus
        self.status = QLabel("Ready.")
        self.bar = QProgressBar()
        self.bar.setMaximumWidth(260)
        self.bar.setRange(0, 1000)
        self.bar.setVisible(False)
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(self.bar)

        fm = self.menuBar().addMenu("&File")
        for text, key, fn in (("Add pictures...", QKeySequence.Open, self.add_dialog),
                              ("Add pictures (simple file chooser)...", None, lambda: self.add_dialog(native=False)),
                              ("Download AI models...", None, self.show_models), ("Paste picture", QKeySequence.Paste, self.paste),
                              ("Save this picture", QKeySequence.Save, lambda: self.save([self.current])), ("Quit", QKeySequence.Quit, self.close)):
            a = QAction(text, self)
            if key is not None:
                a.setShortcut(key)
            a.triggered.connect(fn)
            fm.addAction(a)
        em = self.menuBar().addMenu("&Edit")
        a = QAction("Undo touch-up", self)
        a.setShortcut(QKeySequence.Undo)
        a.triggered.connect(self.undo)
        em.addAction(a)
        theme.add_menu(self, self.settings)
        hm = self.menuBar().addMenu("&Help")
        for text, fn in (("Tips for better results", self.tips), ("Download AI models...", self.show_models),
                         ("Open the models folder", self.open_models), ("About", self.about)):
            a = QAction(text, self)
            a.triggered.connect(fn)
            hm.addAction(a)

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(90)
        self.timer.timeout.connect(self.refresh_view)
        self.load_settings()
        self.model_changed()
        self._built = True
        self.update_buttons()
        theme.bus.changed.connect(lambda *_: self.update_buttons())

    # ---------- small helpers
    @staticmethod
    def _labeled(text, widget):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        lab = QLabel(text)
        lab.setMinimumWidth(95)
        h.addWidget(lab)
        h.addWidget(widget, 1)
        return w

    def _slider(self, layout, text, lo, hi, value, tip):
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(value)
        s.setToolTip(tip)
        s.valueChanged.connect(self.changed)
        layout.addWidget(self._labeled(text, s))
        return s

    def load_settings(self):
        s = self.settings
        i = self.model.findData(s.value("model", models.DEFAULT))
        self.model.setCurrentIndex(max(0, i))
        self.crisp.setValue(int(s.value("crisp", 30)))
        self.shift.setValue(int(s.value("shift", 0)))
        self.soft.setValue(int(s.value("soft", 0)))
        self.fix.setChecked(s.value("fix", "true") == "true")
        self.bg_buttons.get(str(s.value("bg", "transparent")), self.bg_buttons["transparent"]).setChecked(True)
        c = str(s.value("color", "255,255,255")).split(",")
        self.bg_color = tuple(int(x) for x in c) if len(c) == 3 else (255, 255, 255)
        self.shadow.setValue(int(s.value("shadow", 0)))
        self.crop.setChecked(s.value("crop", "false") == "true")
        i = self.fmt.findData(s.value("fmt", "png"))
        self.fmt.setCurrentIndex(max(0, i))
        self.mask.setChecked(s.value("mask", "false") == "true")
        self.out_dir = str(s.value("out_dir", ""))
        if self.out_dir and os.path.isdir(self.out_dir) and s.value("where", "same") == "dir":
            self.where_dir.setChecked(True)
        self.dir_btn.setText(f"Folder: {os.path.basename(self.out_dir)}" if self.out_dir else "Choose folder...")
        self.brush.setValue(int(s.value("brush", 24)))
        self.canvas.radius = self.brush.value()
        self.update_swatch()

    def save_settings(self):
        s = self.settings
        s.setValue("model", self.model.currentData())
        for k, w in (("crisp", self.crisp), ("shift", self.shift), ("soft", self.soft), ("shadow", self.shadow), ("brush", self.brush)):
            s.setValue(k, w.value())
        s.setValue("fix", "true" if self.fix.isChecked() else "false")
        s.setValue("bg", self.bg_kind())
        s.setValue("color", ",".join(str(x) for x in self.bg_color))
        s.setValue("crop", "true" if self.crop.isChecked() else "false")
        s.setValue("fmt", self.fmt.currentData())
        s.setValue("mask", "true" if self.mask.isChecked() else "false")
        s.setValue("out_dir", self.out_dir)
        s.setValue("where", "dir" if self.where_dir.isChecked() else "same")

    def bg_kind(self):
        return next(k for k, b in self.bg_buttons.items() if b.isChecked())

    def update_swatch(self):
        r, g, b = self.bg_color
        self.swatch.setStyleSheet(f"background: rgb({r},{g},{b}); border: 1px solid gray;")

    def edit_settings(self):
        """All the choices in the left panel as an engine.Settings."""
        return engine.Settings(
            model=self.model.currentData(), strictness=self.crisp.value() / 100.0, shift=float(self.shift.value()) / 2.0,
            feather=self.soft.value() / 4.0, fix_edges=self.fix.isChecked(), background=self.bg_kind(), color=self.bg_color,
            image_path=self.bg_image_path, shadow=self.shadow.value() / 100.0 * 0.6, crop=self.crop.isChecked())

    def model_changed(self, *_):
        """Refresh the labels (which models are downloaded)."""
        for i, m in enumerate(models.MODELS):
            self.model.setItemText(i, m.label.split(" - ")[0] + ("   ✓" if models.is_ready(m.key) else "   (needs download)"))
            self.model.setItemData(i, m.label, Qt.ToolTipRole)
        m = models.BY_KEY[self.model.currentData()]
        self.model_note.setText(m.note + ("" if models.is_ready(m.key) else " Downloaded once, then it works offline."))
        self.update_dl_button()

    def update_dl_button(self):
        m = models.BY_KEY[self.model.currentData()]
        if self.downloader is not None:
            self.dl_btn.setText("Stop the download")
            self.dl_btn.setVisible(True)
        else:
            self.dl_btn.setText(f"Download this AI model ({models.missing_size(m.key) / 1e6:.0f} MB)")
            self.dl_btn.setVisible(not models.is_ready(m.key))
        self.dl_btn.setEnabled(self.saver is None)

    def model_picked(self, *_):
        """You chose another AI model: ask it again for every picture."""
        self.model_changed()
        if not self.jobs or self.busy():
            return
        key = self.model.currentData()
        for j in self.jobs:
            if j.state in ("ready", "failed") and j.model != key:
                j.state = "waiting"
        for i in range(len(self.jobs)):
            self.refresh_item(i)
        self.refresh_view()
        self.ensure_model_then_work()

    def busy(self):
        return any(t is not None for t in (self.finder, self.downloader, self.saver))

    def update_buttons(self):
        busy = self.busy()
        job = self.jobs[self.current] if self.current is not None else None
        ready = bool(job and job.state == "ready")
        self.save_one.setEnabled(ready and self.saver is None)
        self.save_all.setEnabled(bool(self.jobs) and self.saver is None and self.downloader is None)
        for t in (self.tools["keep"], self.tools["erase"], self.undo_btn, self.reset_btn):
            t.setEnabled(ready)
        self.color_btn.setEnabled(self.bg_kind() == "color")
        self.image_btn.setEnabled(self.bg_kind() == "image")
        self.model.setEnabled(self.finder is None and self.downloader is None)
        self.update_dl_button()
        self.hint.setText("Paint with Keep / Erase to fix mistakes. Mouse wheel zooms, right mouse button moves the picture." if ready else "")

    # ---------- picture list
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    def add_dialog(self, native=True):
        pattern = " ".join("*" + x for x in sorted(imageio.IMAGE_EXTS))
        opts = QFileDialog.Option.DontUseNativeDialog if native is False else QFileDialog.Option(0)
        found, _ = QFileDialog.getOpenFileNames(self, "Choose pictures", str(self.settings.value("last_dir", os.path.expanduser("~"))),
                                                f"Pictures ({pattern});;All files (*)", options=opts)
        if found:
            self.settings.setValue("last_dir", os.path.dirname(found[0]))
            self.add_paths(found)

    def paste(self):
        img = QApplication.clipboard().image()
        if img.isNull():
            self.status.setText("There is no picture on the clipboard.")
            return
        folder = paths.app_home() / "pasted"
        folder.mkdir(exist_ok=True)
        path = str(folder / f"pasted_{time.strftime('%Y%m%d_%H%M%S')}.png")
        img.save(path)
        self.add_paths([path])

    def add_paths(self, found):
        files = []
        for p in found:
            if os.path.isdir(p):
                for folder, _d, names in os.walk(p):
                    files += [os.path.join(folder, n) for n in sorted(names) if imageio.is_image(n)]
            elif imageio.is_image(p):
                files.append(p)
        have = {j.path for j in self.jobs}
        bad = []
        for p in files:
            if p in have:
                continue
            try:
                from PIL import Image
                with Image.open(p) as im:
                    im.draft("RGB", (200, 200))
                    im.load()
                    small = np.asarray(im.convert("RGB"))
            except Exception:
                bad.append(os.path.basename(p))
                continue
            icon = thumb_icon(small)
            self.files.blockSignals(True)                  # no half-finished state while the new row is added
            try:
                self.jobs.append(Job(p))
                self.files.addItem(QListWidgetItem(icon, ""))
            finally:
                self.files.blockSignals(False)
            self.refresh_item(len(self.jobs) - 1)
            have.add(p)
        if bad:
            QMessageBox.warning(self, "Some files were skipped", "These could not be opened as pictures:\n" + "\n".join(bad[:10]))
        if self.jobs and self.files.currentRow() < 0:
            self.files.setCurrentRow(0)
        if self.jobs:
            self.status.setText(f"{len(self.jobs)} picture(s) added.")
            QTimer.singleShot(0, self.after_add)           # after the click has been fully handled

    def after_add(self):
        if not self.jobs:
            return
        if models.is_ready(self.model.currentData()):
            self.queue_work()
        else:
            self.ask_download()

    def refresh_item(self, i):
        j = self.jobs[i]
        item = self.files.item(i)
        item.setText(f"{MARK[j.state]}  {os.path.basename(j.path)}")
        item.setToolTip(j.path + (f"\n{j.error}" if j.error else ""))

    def remove_selected(self):
        i = self.files.currentRow()
        if i >= 0 and self.finder is None and self.saver is None:
            self.files.takeItem(i)
            del self.jobs[i]
            self.current = None
            self.select_job(self.files.currentRow())

    def clear_all(self):
        if self.finder is None and self.saver is None:
            self.files.clear()
            self.jobs.clear()
            self.current = None
            self.select_job(-1)

    def select_job(self, row):
        self.current = row if 0 <= row < len(self.jobs) else None
        self.canvas.image = None                          # start with the whole picture in view
        self.refresh_view()
        self.update_buttons()
        if self.current is not None and self.jobs[self.current].state == "waiting":
            self.queue_work()

    # ---------- AI work
    def ensure_model_then_work(self):
        key = self.model.currentData()
        if models.is_ready(key):
            self.queue_work()
            return
        self.ask_download()

    def ask_download(self):
        key = self.model.currentData()
        if self.downloader is None and self.jobs and not models.is_ready(key):
            m = models.BY_KEY[key]
            box = QMessageBox(QMessageBox.Question, "Download the AI model",
                              f"ClearCut needs the \"{m.label}\" AI model once (about {models.missing_size(key) / 1e6:.0f} MB).\n"
                              "After that it works without internet.\n\nDownload it now?",
                              QMessageBox.Yes | QMessageBox.No, self)
            box.setInformativeText("You can also download it later with the button under \"AI model\", or from File > Download AI models.")
            if box.exec() == QMessageBox.Yes:
                self.begin_download(key)

    def download_clicked(self):
        if self.downloader is not None:
            self.cancel_download()
        else:
            self.begin_download(self.model.currentData())

    def download_model(self, key):
        if self.downloader is None and not models.is_ready(key):
            self.begin_download(key)

    def cancel_download(self):
        if self.downloader is not None:
            self.downloader.cancel()

    def show_models(self):
        ModelsDialog(self).exec()

    def begin_download(self, key):
        if self.downloader is not None or models.is_ready(key):
            return
        self.downloader = Downloader(key)
        d = self.downloader
        d.progress.connect(lambda done, total: (self.bar.setValue(int(1000 * done / total)),
                                                self.status.setText(f"Downloading the AI model: {done / 1e6:,.0f} of {total / 1e6:,.0f} MB")))
        d.ok.connect(lambda: self.end_download("Model downloaded.", True))
        d.failed.connect(lambda msg: (self.end_download("Download failed.", False), QMessageBox.warning(self, "Download failed", msg)))
        d.stopped.connect(lambda: self.end_download("Download stopped.", False))
        self.bar.setVisible(True)
        self.bar.setValue(0)
        d.start()
        self.update_buttons()

    def end_download(self, text, go):
        if self.downloader:
            self.downloader.wait(3000)
        self.downloader = None
        self.bar.setVisible(False)
        self.status.setText(text)
        self.model_changed()
        self.update_buttons()
        if go:
            self.queue_work()

    def queue_work(self):
        if self.finder is not None or self.downloader is not None or not self.jobs:
            return
        key = self.model.currentData()
        if not models.is_ready(key):
            self.canvas.message = ("The AI model is not downloaded yet.\n"
                                   "Click \"Download this AI model\" on the left (or File > Download AI models).")
            self.canvas.update()
            return
        order = list(range(len(self.jobs)))
        if self.current is not None:                      # the picture you are looking at goes first
            order.remove(self.current)
            order.insert(0, self.current)
        work = [(i, self.jobs[i].path) for i in order if self.jobs[i].state in ("waiting",)]
        if not work:
            return
        self.finder = FindWorker(work, key)
        f = self.finder
        f.started_one.connect(self.on_started)
        f.done.connect(self.on_found)
        f.failed.connect(self.on_failed)
        f.finished.connect(self.on_finder_finished)
        self.bar.setVisible(True)
        self.bar.setRange(0, 0)                           # moving bar: "working"
        f.start()
        self.update_buttons()

    def on_started(self, i):
        self.jobs[i].state = "working"
        self.refresh_item(i)
        self.status.setText(f"Finding the subject in {os.path.basename(self.jobs[i].path)}...")
        if self.current == i:
            self.refresh_view()

    def on_found(self, i, rgb, alpha):
        j = self.jobs[i]
        j.rgb, j.alpha, j.state, j.error = rgb, alpha, "ready", ""
        j.model = self.finder.key if self.finder else self.model.currentData()
        if j.edits is None or j.edits.keep.shape != alpha.shape:
            j.edits = engine.Edits(alpha.shape)
        self.refresh_item(i)
        if self.current == i:
            self.refresh_view()
            self.update_buttons()

    def on_failed(self, i, msg):
        j = self.jobs[i]
        j.state, j.error = "failed", msg
        self.refresh_item(i)
        self.status.setText(f"{os.path.basename(j.path)}: {msg}")
        if self.current == i:
            self.refresh_view()

    def on_finder_finished(self):
        self.finder = None
        self.bar.setVisible(False)
        self.bar.setRange(0, 1000)
        ready = sum(j.state == "ready" for j in self.jobs)
        self.status.setText(f"{ready} of {len(self.jobs)} picture(s) ready.")
        self.update_buttons()
        if any(j.state == "waiting" for j in self.jobs):
            self.queue_work()

    # ---------- showing the picture
    def changed(self, *_):
        if not self._built:
            return
        self.update_buttons()
        self.timer.start()

    def refresh_view(self, *_):
        if self.current is None:
            self.canvas.message = "Add pictures to begin."
            self.canvas.set_image(None)
            return
        j = self.jobs[self.current]
        if j.state != "ready":
            self.canvas.image = None
            self.canvas.message = {"working": "Finding the subject...", "failed": j.error or "This picture could not be processed.",
                                   }.get(j.state, "Waiting...")
            self.canvas.update()
            return
        view = next(k for k, b in self.views.items() if b.isChecked())
        s = self.edit_settings()
        if view == "original":
            arr = j.rgb
        else:
            alpha = engine.finish_alpha(j.alpha, s, j.edits)
            if view == "mask":
                arr = np.repeat((alpha * 255 + 0.5).astype(np.uint8)[..., None], 3, axis=2)
            else:
                if s.background == "image" and self.bg_image is None and self.bg_image_path:
                    self.bg_image = imageio.load(self.bg_image_path)
                if s.background == "transparent":
                    bg = compose.checkerboard(*alpha.shape, cell=max(8, max(alpha.shape) // 60))
                else:
                    bg = compose.make_background(s.background, j.rgb.shape, j.rgb, s.color, self.bg_image, s.blur)
                arr = compose.composite(j.rgb, alpha, bg, s.fix_edges, s.shadow)
        self.canvas.set_image(arr)

    def on_stroke(self, points):
        if self.current is None or self.jobs[self.current].state != "ready" or self.canvas.tool == "hand":
            return
        j = self.jobs[self.current]
        j.edits.snapshot()
        j.edits.paint(self.canvas.tool, points, self.canvas.radius / self.canvas.scale)
        self.refresh_view()

    def undo(self):
        if self.current is not None and self.jobs[self.current].edits and self.jobs[self.current].edits.undo():
            self.refresh_view()

    def reset_edits(self):
        if self.current is not None and self.jobs[self.current].edits:
            self.jobs[self.current].edits.clear()
            self.refresh_view()

    # ---------- background choices
    def choose_color(self):
        c = QColorDialog.getColor(QColor(*self.bg_color), self, "Background colour")
        if c.isValid():
            self.bg_color = (c.red(), c.green(), c.blue())
            self.update_swatch()
            self.changed()

    def choose_bg_image(self):
        pattern = " ".join("*" + x for x in sorted(imageio.IMAGE_EXTS))
        p, _ = QFileDialog.getOpenFileName(self, "Background picture", self.settings.value("last_dir", os.path.expanduser("~")),
                                           f"Pictures ({pattern})")
        if p:
            self.bg_image_path, self.bg_image = p, None
            self.image_btn.setText(f"Picture: {os.path.basename(p)}")
            self.changed()

    def choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Where should the results go?", self.out_dir or os.path.expanduser("~"))
        if d:
            self.out_dir = d
            self.where_dir.setChecked(True)
            self.dir_btn.setText(f"Folder: {os.path.basename(d)}")

    # ---------- saving
    def save(self, indices):
        indices = [i for i in indices if i is not None and 0 <= i < len(self.jobs)]
        if not indices or self.saver is not None:
            return
        key = self.model.currentData()
        if any(self.jobs[i].state != "ready" for i in indices) and not models.is_ready(key):
            self.ensure_model_then_work()
            return
        s = self.edit_settings()
        if s.background == "image" and not self.bg_image_path:
            QMessageBox.information(self, "Background picture", "Choose a picture for the background first, or pick another background.")
            return
        work = []
        for i in indices:
            j = self.jobs[i]
            work.append((i, j.path, j.alpha if j.state == "ready" else None, j.edits if (j.state == "ready" and j.edits) else None))
        folder = self.out_dir if (self.where_dir.isChecked() and self.out_dir) else None
        self.saver = SaveWorker(work, s, folder, self.fmt.currentData(), self.mask.isChecked())
        w = self.saver
        w.progress.connect(lambda n, total: (self.bar.setRange(0, 1000), self.bar.setValue(int(1000 * n / max(total, 1))),
                                             self.status.setText(f"Saving {min(n + 1, total)} of {total}...")))
        w.one.connect(lambda i, files: self.jobs[i].saved.extend(files))
        w.failed.connect(lambda i, msg: self.status.setText(f"{os.path.basename(self.jobs[i].path)}: could not save ({msg})"))
        w.finished.connect(self.on_saved)
        self.bar.setVisible(True)
        self.bar.setValue(0)
        w.start()
        self.update_buttons()

    def on_saved(self):
        done = [j for j in self.jobs if j.saved]
        self.saver = None
        self.bar.setVisible(False)
        last = self.jobs[self.current].saved[-1] if self.current is not None and self.jobs[self.current].saved else ""
        self.status.setText(f"Saved. {os.path.basename(last)}" if last else "Finished.")
        for j in self.jobs:
            j.saved = []
        self.update_buttons()
        if done:
            self.last_saved = done[0]

    # ---------- help
    def tips(self):
        QMessageBox.information(self, "Tips for better results", (
            "• The 'Good' model is best for most pictures. Use 'People' for portraits and 'Drawings and anime' for illustrations.\n"
            "• If a little of the old background is left, use Edit > Erase and paint over it. If something was cut away by mistake, use Keep.\n"
            "• A thin outline of the old background: move 'Shrink / grow edge' a little to the left.\n"
            "• Hair and fur look best with 'Clean edge colours' ticked and a soft or coloured background.\n"
            "• Results are never overwritten: if name_cutout.png exists, the next one is name_cutout (2).png."))

    def open_models(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.models_dir())))

    def about(self):
        QMessageBox.about(self, "About ClearCut", f"ClearCut {__version__}\nRemoves the background from pictures.\nRuns entirely on your computer.\n"
                          "AI models: U2-Net, IS-Net (Apache-2.0) via the rembg project.")

    def closeEvent(self, e):
        if self.busy():
            if QMessageBox.question(self, "Stop?", "ClearCut is still working. Stop and close?") != QMessageBox.Yes:
                e.ignore()
                return
            for t in (self.finder, self.downloader, self.saver):
                if t:
                    t.cancel()
                    t.wait(8000)
        self.save_settings()
        super().closeEvent(e)


def install_crash_log():
    """Any error (even a hard crash) is written to crash.log in ClearCut's folder, and Python errors are shown in a window
    instead of the program just disappearing."""
    log = paths.app_home() / "crash.log"
    try:
        faulthandler.enable(open(log, "a", buffering=1))
    except Exception:
        pass

    def report(kind, value, tb):
        text = "".join(traceback.format_exception(kind, value, tb))
        try:
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n{text}")
        except Exception:
            pass
        sys.stderr.write(text)
        try:
            if QApplication.instance() and threading.current_thread() is threading.main_thread():
                QMessageBox.critical(None, "ClearCut hit a problem",
                                     f"Something went wrong, but ClearCut is still running.\n\n{kind.__name__}: {value}\n\n"
                                     f"Details were saved in:\n{log}")
        except Exception:
            pass

    sys.excepthook = report
    threading.excepthook = lambda a: report(a.exc_type, a.exc_value, a.exc_traceback)
    return log


def run():
    app = QApplication(sys.argv)
    install_crash_log()
    app.setApplicationName("ClearCut")
    theme.init(QSettings(ORG, ORG))
    w = MainWindow()
    w.show()
    return app.exec()
