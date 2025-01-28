import toml
import json
import os
import matplotlib.pyplot as plt
import polars as pl
import sciris as sc
import seaborn as sns
import numpy as np
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm

os.chdir(sc.thisdir())
root_dir = Path(__file__).parents[1]

sns.set_theme(style='ticks')
plt.rcParams['figure.dpi'] = 200

config = toml.load(root_dir / 'migrate' / 'migrate.toml')['config']
models = config['models']
if 'llama3-70b' in models:
    models.remove('llama3-70b')

files = sc.getfilepaths('coverage3', '*.json')
prefix='coverage_tests_'

df = defaultdict(list)
for file in tqdm(files):
    with open(file) as f:
        meta = file.stem[len(prefix):].split('_')
        (method, model, trial, file) = tuple(meta)
        data = json.load(f)
        df['method'].append(method)
        df['model'].append(model)
        df['trial'].append(trial)
        df['file'].append(file)
        df['coverage'].append(data['totals']['percent_covered']/100)

df = pl.DataFrame(df)
df = df.filter(pl.col('model') != 'llama3-70b')

plt.figure()
sns.stripplot(data=df, x="method", y="coverage", size=4, hue='model')
plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
plt.tight_layout()
plt.savefig('coverage3_tests_stripplot.png')

plt.figure(figsize=(10,5))
sns.violinplot(data=df, x="method", y="coverage", hue='model')
plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
plt.tight_layout()
plt.savefig('coverage3_tests_boxplot.png')

# split out into subplots by model
nx = 3 
ny = np.ceil(len(models) / nx)
for i, model in enumerate(models):
    group = df.filter(pl.col('model') == model)
print(df.shape)