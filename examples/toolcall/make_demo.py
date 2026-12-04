"""Rebuild the synthetic tool-calling demo files in this folder.

    python examples/toolcall/make_demo.py

The generator lives in basediff/core/demo.py, so `basediff demo` works without a clone.
"""
from pathlib import Path

from basediff.core.demo import build

if __name__ == "__main__":
    paths = build(Path(__file__).parent)
    print("wrote " + ", ".join(p.name for p in paths.values()))
