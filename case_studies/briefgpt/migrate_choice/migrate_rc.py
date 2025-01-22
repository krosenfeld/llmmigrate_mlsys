"""
Use the repository for context
"""
import toml
import project
from pathlib import Path
import aimigrate as aim

with open(Path(__file__).parent / 'migrate.toml', 'r') as f:
    config = toml.load(f)['config']

# Method name for migration
method = 'aim-rc'

# The files to migrate
files = config['files']

include = [
    'libs/core/langchain_core/language_models/chat_models.py',
    'libs/core/langchain_core/embeddings/embeddings.py',
    'libs/community/langchain_community/chat_models/openai.py',
    'libs/community/langchain_community/vectorstores/faiss.py',
    'libs/text-splitters/langchain_text_splitters/character.py',
    'libs/community/langchain_community/embeddings/openai.py'
]

# # File to exclude from the migration
exclude = []
submodules_dir = Path(__file__).parents[3] / 'submodules'
project_dir = Path(__file__).parents[1]
for model in config['models']:
    for trial in range(0,config['num_trials']):
        kwargs = {}
        if model.startswith('o1'):
            kwargs['model_kw'] = {'temperature': 1}    
        M = aim.MigrateRepo(
            source_dir = project_dir / '0.0.169', # folder with the code to migrate
            dest_dir = project_dir / '0.3.14.choice' / f'trial-{trial}' / method / model, # folder to output migrated code into
            files = files, # the specific files to migrate
            library = submodules_dir / 'langchain', # can also be the path to the module folder, which must be a github repository (not from pypi)
            library_alias='langchain',
            v_from = config['v_from'], # can be any valid git tag or hash
            v_to = config['v_to'], # ditto
            include = include,
            exclude = exclude,
            model = model, # see mig.Models for list of allowed models
            parallel = False,
            die = False,
            **kwargs        
        )
        M.run()

        # access the database we use for logging timing and cost
        project.ledger.update_ledger(project_dir / 'ledger_choice.json', f'method.{method}_model.{model}_trial.trial-{trial}', M)        