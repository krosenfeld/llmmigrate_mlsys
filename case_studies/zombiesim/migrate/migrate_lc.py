"""
Script to use migrate from starsim v0.5.3 to v2.1.1

Use a large, fixed context
"""
from pathlib import Path
import aimigrate as aim

# The files to migrate
files = [
    'zombie.py',
    'utils.py',
    'example_1.py',
    'example_2.py',
    'example_3.py',
    'example_4.py'
]

# File to exclude from starsim
exclude = [
    "docs/*",
    "tests/*",
    "__init__.py",
    "setup.py",
    'starsim/networks.py',
    'starsim/distributions.py',
    'starsim/diseases/syphilis.py',
]

submodules_dir = Path(__file__).parents[3] / 'submodules'
project_dir = Path(__file__).parents[1]
for model in ['gpt-4o-mini', 'gpt-4o']:
    M = aim.Migrate(
        source_dir = project_dir / '0.5.3', # folder with the code to migrate
        dest_dir = project_dir / '2.1.1' / 'aim_lc' / model, # folder to output migrated code into
        files = files, # the specific files to migrate
        library = submodules_dir / 'starsim', # can also be the path to the module folder, which must be a github repository (not from pypi)
        v_from = '9dc28ffa7ad41f4cea8969673c43654eefd0d473', # can be any valid git tag or hash
        v_to = '6de01639f121c4e7bd6f1c1b1bcccab9b1b79e7f', # ditto
        exclude = exclude,
        model = model, # see mig.Models for list of allowed models
        parallel = False,
        die = False,
    )
    M.run()