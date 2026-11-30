"""Run MeteorCraft from the source checkout."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from meteorcraft_ui.bootstrap import main

if __name__ == "__main__":
    raise SystemExit(main())
