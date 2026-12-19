"""Write the app icon (.ico, 16-256 px) from the same drawing the tray icon uses.

Usage: python packaging/make_icon.py build/masri-flow.ico
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

from masri_flow.ui.tray import make_icon_image

SIZES = [16, 20, 24, 32, 40, 48, 64, 128, 256]


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "build/masri-flow.ico")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Draw large and shrink, so small sizes stay smooth.
    master = make_icon_image("idle", size=1024)
    frames = [master.resize((s, s), Image.Resampling.LANCZOS) for s in SIZES]
    frames[-1].save(out, format="ICO", sizes=[(s, s) for s in SIZES], append_images=frames[:-1])
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
