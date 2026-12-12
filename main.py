#!/usr/bin/env python3
"""Convenience launcher for GestureCrush."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from gesture_crush.app import main

if __name__ == "__main__":
    main()
