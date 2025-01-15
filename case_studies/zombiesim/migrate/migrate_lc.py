"""
Script to use migrate from starsim v0.5.3 to v2.1.1

Use a large, fixed context
"""
import toml
from pathlib import Path
import aimigrate as aim

with open(Path(__file__).parent / 'migrate.toml', 'r') as f:
    config = toml.load(f)['config']

# The files to migrate
files = config['files']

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
for model in config['models']:
    kwargs = {}
    if model .startswith('o1'):
        kwargs['model_kw'] = {'temperature': 1}
    M = aim.Migrate(
        source_dir = project_dir / '0.5.3', # folder with the code to migrate
        dest_dir = project_dir / '2.1.1' / 'aim_lc' / model, # folder to output migrated code into
        files = files, # the specific files to migrate
        library = submodules_dir / 'starsim', # can also be the path to the module folder, which must be a github repository (not from pypi)
        v_from = config['v_from'], # can be any valid git tag or hash
        v_to = config['v_to'], # ditto
        exclude = exclude,
        model = model, # see aim.Models for list of allowed models
        parallel = False,
        die = False,
        **kwargs
    )
    M.run()