"""
Task: See whether the migrated code "highlight" lines that need to be changed
"""
import os
import toml
from pathlib import Path
import project
from collections import defaultdict
import numpy as np
import polars as pl
import sciris as sc
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
os.chdir(sc.thisdir())

sns.set_theme(style='ticks')

root_dir = Path(__file__).parents[1]
config = toml.load(root_dir / 'migrate_choice' / 'migrate.toml')['config']

# list of files
files = config['files']
files.remove('local_chat_utils.py')

# list of models
models = config['models']

# list of methods
methods = ['aim-nc', 'aim-rc', 'aim-lc']

# number of trials
num_trials = config['num_trials']

# loop through the files, assessing each individually
res = defaultdict(list)
for file in tqdm(files):
    # create reference diff
    ref_diff_list = project.io.read_jsonl(root_dir / 'assess_lines' / 'data' / f'ref_filtered_{Path(file).name.split('.')[0]}.jsonl')
    # create a set of lines that were changes
    ref_lines = set()
    for diff in ref_diff_list:
        ref_lines.update(range(diff['lines'][0], diff['lines'][1]+1))    
    for model in models:
        for method in methods:
            for trial in range(num_trials):
                # create the solution diff
                sol_diff = project.Diff(root_dir / '0.0.169'/ file, root_dir / '0.3.14.choice'/ f'trial-{trial}' / method / model / file)
                sol_lines = set()
                for diff in sol_diff.diff_list:
                    sol_lines.update(range(diff['lines'][0], diff['lines'][1]+1))


                with open(sol_diff.file1, 'r') as f:
                    all_lines = f.readlines()
            

                for entry in ref_diff_list:
                    if len(sol_diff.get_diffs_by_lines(entry['lines'])) == 0:
                        continue
                    project.logger(entry['diff'], color='green')
                    project.logger('-----')
                    project.logger(sol_diff.get_diffs_by_lines(entry['lines']), 'yellow')

                res['file'].append(file.split('.')[0])
                res['trial'].append(trial)
                res['model'].append(model)
                res['method'].append(method)
                res['nref'].append(len(ref_lines)) # number of lines changes in the reference
                res['nsol'].append(len(sol_lines)) # number of lines changes in the solution
                res['accuracy'].append(len(ref_lines.intersection(sol_lines)) / len(all_lines)) # accuracy
                res['precision'].append(len(ref_lines.intersection(sol_lines)) / len(sol_lines)) # precision
                res['recall'].append(len(ref_lines.intersection(sol_lines)) / len(ref_lines)) # recall
                res['tp'].append(len(ref_lines.intersection(sol_lines))) # true positives
                res['fp'].append(len(sol_lines - ref_lines)) # false positives

                # print(f'{method}/{model} ({file}): {len(intersect_lines)} out of {len(ref_lines)}')

# construct a dataframe
df = pl.DataFrame(res)

# sum up counts across all the files
df = df.group_by(['model','method', 'trial']).agg(pl.sum('nref'), pl.sum('nsol'), pl.sum('tp'), pl.sum('fp'), pl.mean('accuracy'), pl.mean('precision'), pl.mean('recall'))

# calculate precision and recall
df = df.with_columns((pl.col('tp') / pl.col('nref')).alias('tpr'))
df = df.with_columns((pl.col('fp') / pl.col('nsol')).alias('fpr'))

# save results
df.write_csv(root_dir / 'assess_lines' / 'data' / 'changed_lines.csv')

num_models = len(models)

nx = 3
ny = np.ceil(num_models / nx).astype(int)
fig, axes = plt.subplots(ny, nx, figsize=(nx*5, ny*4), sharex=True, sharey=True)
for i, model in enumerate(models):
    if ny > 1:
        ax = axes[i//nx, i%nx]
    else:
        ax = axes[i]
    data = df.filter(pl.col('model') == model)
    sns.scatterplot(data=data, x='tpr', y='fpr', hue='method', ax=ax, hue_order=methods)
    sns.move_legend(ax, loc='lower right')
    ax.set_title(model)
    # ax.set_ylim(0, 1)
    # ax.set_xlim(0, 1)
plt.tight_layout()
plt.savefig('fpr_tpr.png')

nx = 3
ny = np.ceil(num_models / nx).astype(int)
fig, axes = plt.subplots(ny, nx, figsize=(nx*5, ny*4), sharex=True, sharey=True)
for i, model in enumerate(models):
    if ny > 1:
        ax = axes[i//nx, i%nx]
    else:
        ax = axes[i]
    data = df.filter(pl.col('model') == model)
    sns.scatterplot(data=data, x='accuracy', y='precision', hue='method', ax=ax, hue_order=methods)
    ax.set_title(model)
    sns.move_legend(ax, loc='lower right')
    # ax.set_ylim(0, 1)
    # ax.set_xlim(0, 1)
plt.tight_layout()
plt.savefig('accuracy_precision.png')

def jitter(n, scale=0.001):
    return np.random.uniform(-scale, scale, n)

nx = 3
ny = np.ceil(num_models / nx).astype(int)
fig, axes = plt.subplots(ny, nx, figsize=(nx*5, ny*4), sharex=True, sharey=True)
for i, model in enumerate(models):
    if ny > 1:
        ax = axes[i//nx, i%nx]
    else:
        ax = axes[i]
    data = df.filter(pl.col('model') == model)
    # sns.scatterplot(data=data, x='accuracy', y='recall', hue='method', ax=ax, hue_order=methods)
    n = len(data)
    sns.scatterplot(x=data['accuracy']+jitter(n), y=data['recall']+jitter(n), hue=data['method'], ax=ax, hue_order=methods)
    sns.move_legend(ax, loc='lower right')
    ax.set_title(model)
    # ax.set_ylim(0, 1)
    # ax.set_xlim(0, 1)
plt.tight_layout()
plt.savefig('accuracy_recall.png')

nx = 3
ny = np.ceil(num_models / nx).astype(int)
fig, axes = plt.subplots(ny, nx, figsize=(nx*5, ny*4), sharex=True, sharey=True)
for i, model in enumerate(models):
    if ny > 1:
        ax = axes[i//nx, i%nx]
    else:
        ax = axes[i]
    data = df.filter(pl.col('model') == model)
    # sns.scatterplot(data=data, x='accuracy', y='recall', hue='method', ax=ax, hue_order=methods)
    n = len(data)
    sns.scatterplot(x=data['precision']+jitter(n), y=data['recall']+jitter(n), hue=data['method'], ax=ax, hue_order=methods)
    sns.move_legend(ax, loc='lower right')
    ax.set_title(model)
    # ax.set_ylim(0, 1)
    # ax.set_xlim(0, 1)
plt.tight_layout()
plt.savefig('precision_recall.png')

print("pause")
