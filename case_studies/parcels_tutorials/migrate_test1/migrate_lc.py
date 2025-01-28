"""
Use a large, fixed context
"""
import argparse
import toml
import project
from pathlib import Path
import aimigrate as aim

base_prompt = '''
Here is the diff information for an update to the {library} ({library_alias}) library:
<diff>
{diff}
</diff>

Please fix the code below given these updates to the {library} library to ensure that the code will work.
Maintain the same style, functionality, and structure as the original code.

<code>
{code}
</code>

Refactored code:
'''

parser = argparse.ArgumentParser()
parser.add_argument('--patience', type=int, default=0)
args = parser.parse_args()

with open(Path(__file__).parent / 'migrate.toml', 'r') as f:
    config = toml.load(f)['config']

# Method name for migration
method = 'aim-lc'
if args.patience:
    method += 'p'

# The files to migrate
files = config['files']

# Construct references
include = [
'docs/examples/*.py',
]
exclude = []

submodules_dir = Path(__file__).parents[3] / 'submodules'
project_dir = Path(__file__).parents[1]
for model in config['models']:
    for trial in range(0,config['num_trials']):
        kwargs = {}
        if model .startswith('o1'):
            kwargs['model_kw'] = {'temperature': 1}
        M = aim.MigrateDiff(
            source_dir = project_dir / '2.4.2', # folder with the code to migrate
            dest_dir = project_dir / '3.1.0_test1' / f'trial-{trial}' / method / model, # folder to output migrated code into
            files = files, # the specific files to migrate
            library = submodules_dir / config['module'], # can also be the path to the module folder, which must be a github repository (not from pypi)
            library_alias = 'parcels',
            v_from = config['v_from'], # can be any valid git tag or hash
            v_to = config['v_to'], # ditto
            include = include,
            exclude = exclude,
            model = model, # see aim.Models for list of allowed models
            parallel = False,
            die = False,
            patience = args.patience,
            # base_prompt=base_prompt,
            **kwargs
        )
        M.run()

        # access the database we use for logging timing and cost
        # project.ledger.update_ledger(project_dir / 'ledger.json', f'method.{method}_model.{model}_trial.trial-{trial}', M)        