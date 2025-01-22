"""
Use a large, fixed context
"""
import argparse
import toml
import project
from pathlib import Path
import aimigrate as aim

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

# the new files
include = [
    'libs/core/langchain_core/language_models/chat_models.py',
    'libs/community/langchain_community/chat_models/openai.py',
    'libs/core/langchain_core/embeddings/embeddings.py',
    'libs/community/langchain_community/embeddings/openai.py',
    'libs/community/langchain_community/vectorstores/faiss.py',
    'libs/text-splitters/langchain_text_splitters/character.py',    
]
# and the old files
include += [
    'langchain/chat_models/base.py',
    'langchain/chat_models/openai.py',
    'langchain/embeddings/openai.py',
    'langchain/embeddings/base.py',
    'langchain/vectorstores/faiss.py',
    'langchain/text_splitter.py'
]

# File to exclude from the migration
exclude = []

submodules_dir = Path(__file__).parents[3] / 'submodules'
project_dir = Path(__file__).parents[1]
for model in config['models']:
    for trial in range(0,config['num_trials']):
        kwargs = {}
        if model .startswith('o1'):
            kwargs['model_kw'] = {'temperature': 1}
        M = aim.MigrateDiff(
            source_dir = project_dir / '0.0.169', # folder with the code to migrate
            dest_dir = project_dir / '0.3.14.choice' / f'trial-{trial}' / method / model, # folder to output migrated code into
            files = files, # the specific files to migrate
            library = submodules_dir / config['module'], # can also be the path to the module folder, which must be a github repository (not from pypi)
            library_alias = 'langchain',
            v_from = config['v_from'], # can be any valid git tag or hash
            v_to = config['v_to'], # ditto
            include = include,
            exclude = exclude,
            model = model, # see aim.Models for list of allowed models
            parallel = False,
            die = False,
            patience = args.patience,
            **kwargs
        )
        M.run()

        # access the database we use for logging timing and cost
        project.ledger.update_ledger(project_dir / 'ledger_choice.json', f'method.{method}_model.{model}_trial.trial-{trial}', M)        