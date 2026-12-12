import sys

if len(sys.argv) > 1 and sys.argv[1] in ("cut", "models", "download", "-h", "--help"):
    from .cli import main
    sys.exit(main(sys.argv[1:]))
from .ui import run
sys.exit(run())
