"""The AI models: what is on offer and downloading one (once; after that ClearCut works offline).

All models are the official ONNX files published with the open-source `rembg` project on GitHub.
Each download is checked against a fingerprint (SHA-256) before it is used.
"""
import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import paths

BASE = os.environ.get("CLEARCUT_MODEL_BASE", "https://github.com/danielgatis/rembg/releases/download/v0.0.0/").rstrip("/") + "/"


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class Model:
    key: str
    label: str
    note: str
    file: str
    size: int
    sha256: str
    input_size: int          # the picture is shrunk to input_size x input_size for the AI
    norm: str                # "max": divide by the brightest value, "255": divide by 255
    mean: tuple
    std: tuple
    output: str              # how the answer is turned into 0..1 (only "minmax": stretch it)
    licence: str
    extra: str = ""          # key of a helper model that is also needed (it decides WHICH thing to keep)
    guide: float = 0.0       # 0..1: how strongly the edge is snapped to the real picture (for small, blurry AIs)
    cleanup: bool = False    # fill small holes and drop stray specks


_IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

_ISNET = dict(file="isnet-general-use.onnx", size=178648008, sha256="60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
              norm="255", mean=(0.5, 0.5, 0.5), std=(1.0, 1.0, 1.0), output="minmax", licence="IS-Net, Apache-2.0")

MODELS = [
    Model("fast", "Fast - quick drafts", "For quick previews of simple pictures. 4.6 MB.", "u2netp.onnx", 4574861,
          "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8", 320, "max", *_IMAGENET, "minmax", "U2-Net, Apache-2.0",
          guide=1.0, cleanup=True),
    Model("standard", "Standard - balanced", "A solid everyday choice with edges sharpened to the real picture. 176 MB.", "u2net.onnx", 175997641,
          "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491", 320, "max", *_IMAGENET, "minmax", "U2-Net, Apache-2.0",
          guide=1.0, cleanup=True),
    Model("good", "Good - for most pictures (recommended)", "Sharp edges on objects, animals and people. 179 MB.",
          input_size=1024, **_ISNET),
    Model("people", "People - portraits and groups", "Keeps only the people, with the sharp edges of 'Good'. Needs 'Good' (179 MB) plus a 176 MB helper. "
          "If it finds nobody, it acts like 'Good'.", input_size=1024, extra="_people_finder", cleanup=True, **_ISNET),
    Model("anime", "Drawings and anime", "Made for cartoons and illustrations. 176 MB.", "isnet-anime.onnx", 176069933,
          "f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99", 1024, "255", (0.5, 0.5, 0.5), (1.0, 1.0, 1.0),
          "minmax", "IS-Net anime, Apache-2.0", cleanup=True),
]
# a helper that is never shown in the list: it only finds where the people are
_HELPERS = [
    Model("_people_finder", "People finder", "", "u2net_human_seg.onnx", 175997641,
          "01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c", 320, "max", *_IMAGENET, "minmax", "U2-Net, Apache-2.0"),
]
BY_KEY = {m.key: m for m in MODELS + _HELPERS}
DEFAULT = "good"


def path_of(key, root=None) -> Path:
    return Path(root or paths.models_dir()) / BY_KEY[key].file


def _own_ready(key, root=None) -> bool:
    p = path_of(key, root)
    return p.is_file() and p.stat().st_size == BY_KEY[key].size


def parts(key):
    """The model's own file and its helper's (if it has one): the keys that must all be downloaded."""
    m = BY_KEY[key]
    return ([m.extra] if m.extra else []) + [key]


def is_ready(key, root=None) -> bool:
    return all(_own_ready(k, root) for k in parts(key))


def total_size(key) -> int:
    """Bytes still to be stored on disk for this model (files shared with other models are counted once they are missing)."""
    return sum(BY_KEY[k].size for k in parts(key))


def missing_size(key, root=None) -> int:
    return sum(BY_KEY[k].size for k in parts(key) if not _own_ready(k, root))


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(key, progress=None, cancelled=lambda: False, root=None, base=None):
    """Download one model (and its helper, if it has one); continues a half-finished download.
    progress(done_bytes, total_bytes). Raises RuntimeError with a plain-language message, or Cancelled."""
    todo = [k for k in parts(key) if not _own_ready(k, root)]
    grand = sum(BY_KEY[k].size for k in todo) or 1
    before = 0
    for k in todo:
        _download_one(k, (lambda d, t, o=before: progress(o + d, grand)) if progress else None, cancelled, root, base)
        before += BY_KEY[k].size
    return path_of(key, root)


def _download_one(key, progress=None, cancelled=lambda: False, root=None, base=None):
    m = BY_KEY[key]
    dest = path_of(key, root)
    if _own_ready(key, root):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    url = (base or BASE).rstrip("/") + "/" + m.file
    try:
        have = part.stat().st_size if part.exists() else 0
        if have >= m.size:
            part.unlink()
            have = 0
        req = urllib.request.Request(url, headers={"User-Agent": "ClearCut", **({"Range": f"bytes={have}-"} if have else {})})
        with urllib.request.urlopen(req, timeout=60) as r:
            if have and r.status != 206:                 # the server ignored the resume request: start over
                have = 0
            with open(part, "ab" if have else "wb") as out:
                got = have
                while True:
                    if cancelled():
                        raise Cancelled()
                    chunk = r.read(1 << 18)
                    if not chunk:
                        break
                    out.write(chunk)
                    got += len(chunk)
                    if progress:
                        progress(got, m.size)
    except Cancelled:
        raise                                            # the .part file stays so that the download can continue
    except Exception as e:
        raise RuntimeError(f"Could not download the '{m.key}' model. Check your internet connection and try again: "
                           f"it continues where it stopped. ({type(e).__name__}: {e})")
    if part.stat().st_size != m.size or sha256_of(part) != m.sha256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"The downloaded '{m.key}' model is damaged or incomplete. Please try again.")
    os.replace(part, dest)
    return dest


_sessions = {}


def session(key, root=None):
    """ONNX Runtime session for a downloaded model (kept in memory once opened)."""
    path = str(path_of(key, root))
    if path not in _sessions:
        import onnxruntime as ort
        if not _own_ready(key, root):
            raise RuntimeError(f"The '{key}' model has not been downloaded yet.")
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
        so.log_severity_level = 3
        _sessions[path] = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return _sessions[path]
