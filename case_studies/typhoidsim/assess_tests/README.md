# README
The template (and associated tests) are from https://github.com/starsimhub/typhoidsim/commit/61752a653a32e0cb7d0c761ced8ed3d79c78cdcf.

## Setup
Requirements:
- [clang](https://clang.llvm.org/get_started.html)
- [numba] >= 0.61

Use the `pyproject.toml` in the parentdirecty and, from this directory, copy the `template/` directory to `sandbox/` and install do an editable `pip install -e .`

## Usage
To assess the test coverage we:

1. Take the files in `template/` (this is the working, migrated versions) and copy them into a new directory `sandbox/`.
2. Take the migrated files in `2.2.0/{METHOD}/{MODEL}` and copy them over the files in `sandbox/`.
3. Run the tests from `sandbox/tests` and generate a report:
```bash
coverage run -m pytest test_*.py
coverage json
```

This is captured in `run.sh`.

NB: Currently running with basic test set (no dev_tests).