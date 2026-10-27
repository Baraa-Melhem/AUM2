"""Seven-class WavLM head on the four AUM2 corpora plus BEAT (see src/aum2/training/combined.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from aum2.training.combined import main

if __name__ == "__main__":
    raise SystemExit(main())
