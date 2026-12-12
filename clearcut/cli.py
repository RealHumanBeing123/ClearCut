"""Command line (also handy for testing):
    python -m clearcut models
    python -m clearcut download good
    python -m clearcut cut photo.jpg [more files] [-m good] [-o FOLDER] [-f png|webp|jpg] [--bg color:#ffffff|blur|image:FILE] [--crop] [--mask]
"""
import argparse
import sys

from . import engine, imageio, models


def parse_color(text):
    text = text.lstrip("#")
    return tuple(int(text[i:i + 2], 16) for i in (0, 2, 4))


def _bar(done, total):
    print(f"\r  downloading {done / 1e6:,.0f} of {total / 1e6:,.0f} MB", end="", flush=True)


def main(argv):
    ap = argparse.ArgumentParser(prog="clearcut")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models", help="list the AI models")
    d = sub.add_parser("download", help="download an AI model")
    d.add_argument("model", choices=[m.key for m in models.MODELS])
    c = sub.add_parser("cut", help="remove the background from pictures")
    c.add_argument("files", nargs="+")
    c.add_argument("-m", "--model", default=models.DEFAULT, choices=[m.key for m in models.MODELS])
    c.add_argument("-o", "--out", default=None, help="folder for the results (default: next to each picture)")
    c.add_argument("-f", "--format", default="png", choices=["png", "webp", "jpg"])
    c.add_argument("--bg", default="transparent", help="transparent (default), color:#rrggbb, blur, or image:FILE")
    c.add_argument("--crop", action="store_true", help="trim empty space around the subject")
    c.add_argument("--mask", action="store_true", help="also save the black-and-white mask")
    args = ap.parse_args(argv)

    if args.cmd == "models":
        for m in models.MODELS:
            print(f"{m.key:9} {m.label:48} {'downloaded' if models.is_ready(m.key) else 'not downloaded'}")
        return 0
    if args.cmd == "download":
        models.download(args.model, progress=_bar)
        print()
        return 0

    s = engine.Settings(model=args.model, crop=args.crop)
    if args.bg.startswith("color:"):
        s.background, s.color = "color", parse_color(args.bg[6:])
    elif args.bg == "blur":
        s.background = "blur"
    elif args.bg.startswith("image:"):
        s.background, s.image_path = "image", args.bg[6:]
    elif args.bg != "transparent":
        print("Unknown --bg value:", args.bg)
        return 2
    if not models.is_ready(s.model):
        print(f"Downloading the '{s.model}' model (once)...")
        models.download(s.model, progress=_bar)
        print()
    code = 0
    for path in args.files:
        try:
            for out in engine.process_file(path, s, args.out, args.format, args.mask):
                print("saved", out)
        except Exception as e:
            print(f"{path}: ERROR {e}")
            code = 1
    return code
