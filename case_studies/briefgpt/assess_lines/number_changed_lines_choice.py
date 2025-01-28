"""
Task: See whether the migrated code "highlight" lines that need to be changed
https://seaborn.pydata.org/examples/horizontal_boxplot.html
"""

import os
import toml
from pathlib import Path
import project
from collections import defaultdict
import polars as pl
import sciris as sc
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm

os.chdir(sc.thisdir())

# setup figures
plt.rcParams['figure.dpi'] = 200
sns.set_theme(style="ticks") # , palette='vlag'

root_dir = Path(__file__).parents[1]
config = toml.load(root_dir / "migrate_choice" / "migrate.toml")["config"]

# list of files
files = config["files"]

# list of models
models = config["models"]

# list of methods
methods = ["aim-nc", "aim-rc", "aim-lc", "aim-lcp"]

# number of trials
num_trials = config["num_trials"]

debug = 0
if debug:
    files = [files[0]]
    models = [models[0]]
    methods = [methods[0]]
    num_trials = 1

# loop through the files, assessing each individually
res = defaultdict(list)
for file in tqdm(files):
    # create reference diff
    ref_diff = project.Diff(
        root_dir / "0.0.169" / file, root_dir / "0.3.14.choice" / "mig-human" / file
    )
    ref_diff_list = ref_diff.diff_list
    # ref_diff_list = project.io.read_jsonl(root_dir / 'assess_lines' / 'data' / f'ref_filtered_{Path(file).name.split('.')[0]}.jsonl')
    # create a set of lines that were changes
    ref_lines = set()
    for diff in ref_diff_list:
        ref_lines.update(range(diff["lines"][0], diff["lines"][1] + 1))
    for model in models:
        for method in methods:
            for trial in range(num_trials):
                # create the solution diff
                sol_diff = project.Diff(
                    root_dir / "0.0.169" / file,
                    root_dir
                    / "0.3.14.choice"
                    / f"trial-{trial}"
                    / method
                    / model
                    / file,
                )
                sol_lines = set()
                for diff in sol_diff.diff_list:
                    sol_lines.update(range(diff["lines"][0], diff["lines"][1] + 1))

                if 0:
                    for entry in ref_diff_list:
                        project.logger(entry["diff"], color="green")
                        project.logger("-----")
                        sol_diff_str = sol_diff.get_diffs_by_lines(entry["lines"])
                        if sol_diff_str == "":
                            project.logger("NOTHING", color="red")
                        else:
                            project.logger(sol_diff_str, color="yellow")
                    input("Press Enter to continue...")

                res["file"].append(file.split(".")[0])
                res["trial"].append(trial)
                res["model"].append(model)
                res["method"].append(method)
                res["nref"].append(len(ref_lines))
                res["nsol"].append(len(sol_lines))
                res["tp"].append(
                    len(ref_lines.intersection(sol_lines))
                )  # true positives
                res["fp"].append(len(sol_lines - ref_lines))  # false positives

                # print(f'{method}/{model} ({file}): {len(intersect_lines)} out of {len(ref_lines)}')

# construct a dataframe
df = pl.DataFrame(res)

# sum up counts across all the files
df = df.group_by(["model", "method", "trial"]).agg(
    pl.sum("nref"), pl.sum("nsol"), pl.sum("tp"), pl.sum("fp")
)

# calculate precision and recall
df = df.with_columns((pl.col("tp") / pl.col("nref")).alias("tpr"))
df = df.with_columns((pl.col("fp") / pl.col("nsol")).alias("fpr"))

num_models = len(models)
nx = 3
ny = np.ceil(num_models / nx).astype(int)
fig, axes = plt.subplots(ny, nx, figsize=(nx * 5, ny * 4), sharex=True, sharey=True)
for i, model in enumerate(models):
    if ny > 1:
        ax = axes[i // nx, i % nx]
    else:
        ax = axes[i]
    data = df.filter(pl.col("model") == model)
    sns.scatterplot(data=data, x="tpr", y="fpr", ax=ax, hue="method", hue_order=methods)
    # sns.swarmplot(data=data, x="method", y="tpr", ax=ax, hue_order=methods)
    ax.set_title(model)
plt.tight_layout()
plt.savefig("fig1_choice.png")

fig, axes = plt.subplots(ny, nx, figsize=(nx * 5, ny * 4), sharex=True, sharey=True)
for i, model in enumerate(models):
    if ny > 1:
        ax = axes[i // nx, i % nx]
    else:
        ax = axes[i]
    data = df.filter(pl.col("model") == model)
    sns.boxplot(data=data, y='tpr', x='method', orient='x', ax=ax, order=methods, color='skyblue')
    ax.set_title(model)
    ax.set_ylim(0,1)
plt.tight_layout()
plt.savefig("fig2_choice.png")

print("pause")
