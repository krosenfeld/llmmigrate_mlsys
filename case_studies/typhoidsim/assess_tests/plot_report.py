import json
import os
import matplotlib.pyplot as plt
import polars as pl
import sciris as sc
import seaborn as sns
import project
from collections import defaultdict
os.chdir(sc.thisdir())

# setup the plot
sns.set_theme(style='ticks')

# test passing reports
# load passing data
passing_files = sc.getfilepaths('reports', 'passing*.json')
df = defaultdict(list)
for file in passing_files:
    passing_data = project.read_json(file)
    fi = file.stem.split('_') # file info
    method, model, trial = (fi[1], fi[2], fi[3])    
    df['method'].append(method)
    df['model'].append(model)
    df['trial'].append(trial)
    if 'failed' not in passing_data['summary']:
        df['passing'].append(0)
    else:
        df['passing'].append(1 - passing_data['summary']['failed'] / passing_data['summary']['collected'])

    for k in ['failed', 'total', 'collected']:
        df[k].append(passing_data['summary'].get(k, 0))
df_passing = pl.DataFrame(df)

fig, axes = plt.subplots(1,3, figsize=(10,3))
models = ['gpt-4o-mini', 'gpt-4o', 'o1']
print(df_passing['model'].n_unique())
assert( len(models) == df_passing['model'].n_unique()), "Models do not match"
for i, model in enumerate(models):
    ax = axes[i]
    df = df_passing.filter(pl.col('model') == model)
    sns.barplot(data=df, x='method', y='passing', ax=ax)
    sns.stripplot(data=df, x='method', y='passing', ax=ax, color='black', size=5)
    ax.set_xlabel(model)
    ax.set_ylim(0,1)
plt.tight_layout()
plt.savefig('passing.png')

print("pause")