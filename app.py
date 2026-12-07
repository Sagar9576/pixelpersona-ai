"""Entrypoint for the PixelPersona AI Streamlit Studio.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly via `streamlit run app.py` without requiring `pip install -e .`
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixelpersona.studio.app_ui import run_studio  # noqa: E402

if __name__ == "__main__":
    run_studio()
