"""Make tests independent of unrelated host-wide environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["DEBUG"] = "false"
os.environ["HF_HOME"] = str(ROOT / ".cache" / "huggingface")
