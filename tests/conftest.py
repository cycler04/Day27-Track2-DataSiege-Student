import sys
from pathlib import Path

# Make harness modules importable
HARNESS_DIR = str(Path(__file__).parent.parent / "harness")
CHILD_ENV_DIR = str(Path(__file__).parent.parent / "harness" / "child_env")

if HARNESS_DIR not in sys.path:
    sys.path.insert(0, HARNESS_DIR)
if CHILD_ENV_DIR not in sys.path:
    sys.path.insert(0, CHILD_ENV_DIR)
