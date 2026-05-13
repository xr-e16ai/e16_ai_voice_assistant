import os
from pathlib import Path

def get_project_root() -> str:
    """Returns the absolute path to the project root."""
    return str(Path(__file__).parent.parent.absolute())
