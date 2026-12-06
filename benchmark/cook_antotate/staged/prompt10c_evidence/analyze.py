"""Aggregate-analysis entry point with explicit case-study/repository imports.

The bound scientific/transport/analysis source files remain byte-for-byte intact.
"""
import json
from pathlib import Path
import sys

STAGE = Path(__file__).resolve().parent.parent
REPO = STAGE.parents[2]
assert Path(sys.executable).resolve() == (REPO.parents[2] / 'aaaim/Scripts/python.exe').resolve()
sys.path[:0] = [str(STAGE), str(REPO)]
from prompt10c_analysis import analyze

if __name__ == '__main__':
    print(json.dumps(analyze(), indent=2))
