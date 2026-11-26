from __future__ import annotations

import sys
from pathlib import Path

# Allow running `python main.py ...` directly from repo root without editable install
_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from benchmark.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
