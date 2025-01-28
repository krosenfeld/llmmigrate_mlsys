"""
Use the repository for context
"""
import toml
import project
from pathlib import Path
import aimigrate as aim

base_prompt = """
Below is some code for the {library} ({library_alias}) library:

<code>
{library_code}
</code>

Please fix the code below to ensure it will work with the {library} library.
Maintain the same style, functionality, and structure as the original code.

<code>
{code}
</code>

Refactored code:
"""

with open(Path(__file__).parent / 'migrate.toml', 'r') as f:
    config = toml.load(f)['config']

# Method name for migration
method = 'aim-rc'

# The files to migrate
files = config['files']

# Construct references
# include = [
#     'parcels/field.py',
#     'parcels/fieldset.py',
#     'parcels/particleset.py',
#     'parcels/particle.py',
#     'parcels/application_kernels/advection.py',
#     'parcels/tools/statuscodes.py'
# ]
include = ['docs/examples/tutorial_kernelloop.ipynb']
exclude = []

submodules_dir = Path(__file__).parents[3] / 'submodules'
project_dir = Path(__file__).parents[1]
for model in config['models']:
    for trial in range(0,config['num_trials']):
        kwargs = {}
        if model.startswith('o1'):
            kwargs['model_kw'] = {'temperature': 1}    
        M = aim.MigrateRepo(
            source_dir = project_dir / '2.4.2', # folder with the code to migrate
            dest_dir = project_dir / '3.1.0_test2' / f'trial-{trial}' / method / model, # folder to output migrated code into
            files = files, # the specific files to migrate
            library = submodules_dir / config['module'], # can also be the path to the module folder, which must be a github repository (not from pypi)
            library_alias='parcels',
            v_from = config['v_from'], # can be any valid git tag or hash
            v_to = config['v_to'], # ditto
            include = include,
            exclude = exclude,
            model = model, # see mig.Models for list of allowed models
            parallel = False,
            die = False,
            # base_prompt=base_prompt,
            **kwargs        
        )
        M.run()

        # access the database we use for logging timing and cost
        # project.ledger.update_ledger(project_dir / 'ledger.json', f'method.{method}_model.{model}_trial.trial-{trial}', M)        