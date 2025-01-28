from pathlib import Path

__all__ = []

root = Path(__file__).resolve().parents[1]

# directory with figures
figures = root / "figures"

# directory with case studies
case_studies = root / "case_studies"

# directory with submodules
submodules = root / "submodules"