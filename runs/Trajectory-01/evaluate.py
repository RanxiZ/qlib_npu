# coding: utf-8
"""Current official scoring delegates to ROUND_DOWN; old implementation archived."""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).resolve().parents[1]/"Truncation-01"/"score.py"),run_name="__main__")
