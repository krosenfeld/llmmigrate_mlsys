import matplotlib.pyplot as plt
import polars as pl
import sciris as sc
import seaborn as sns
import json
import os
from collections import defaultdict

sns.set_theme(style='ticks')

os.chdir(sc.thisdir())

# files = sc.getfilepaths('coverage', '*.json')
files = sc.getfilepaths('coverage_choice', '*.json')

print(files)

df = defaultdict(list)
for file in files:
    with open(file) as f:
        data = json.load(f)
    fi = file.stem.split('_') # file info
    method, model, trial = (fi[1], fi[2], fi[3])
    df['method'].append(method)
    df['model'].append(model)
    df['trial'].append(trial)
    df['coverage'].append(data['totals']['percent_covered'])

df = pl.DataFrame(df)

fig, ax = plt.subplots()
sns.swarmplot(data=df, x='method', y='coverage', hue='model', ax=ax)
# put the legend out of the plot
plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
ax.set_ylim(0, 40)
plt.tight_layout()
plt.savefig('coverage_choice.png')

print('Done.')