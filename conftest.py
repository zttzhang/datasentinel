"""Make the project root importable during tests (so `import core...` works)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
