"""Run the source tree without installing it first."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from eccoea_asaa.cli import main  # noqa: E402


raise SystemExit(main())
