# llmmigrate_paper
Code for conference paper on LLMMigrate

## Setup
0. Install [`uv`](https://github.com/astral-sh/uv). We use `uv` to manage the environments for running `llmmigrate` and the case studes.


## Usage

## Adding case studies
The python modules for each case study are stored in the `submodules/` directory. You can add a submodule to this directory:
```bash
git submodule add https://github.com/user/submodule-repo.git submodules/submodule-repo
```
The location of the module is then presented to the `Migration` object e.g.:
```python
    M = mig.Migrate(
        ...
        library = 'llmmigrate_paper' / 'submodule-repo',  # resolve your own path (e.g., os.path.isdir(library) == True)
        ...
    )
```
Each case study should have its own environment and pypromect.toml initialized in the `case_studies/` directory e.g.,:
```bash
cd case_studes/new_study
uv init .
uv venv
```
and to initialize the environment (from `case_studes/new_study`):
```bash
source .venv/bin/activate
```
You can then add your module to this project, making sure it is the final version for the migration e.g.,:
```bash
uv add my_submodule==2.0
```

## Notes
- Managing dependencies using `uv`: https://docs.astral.sh/uv/concepts/projects/dependencies/#git. For example:
```bash
uv add git+https://github.com/starsimhub/starsim.git --rev 6de01639f121c4e7bd6f1c1b1bcccab9b1b79e7f
```