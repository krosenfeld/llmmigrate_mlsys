import os
from pathlib import Path
import matplotlib.pyplot as plt
import sciris as sc
import seaborn as sns
import polars as pl
import pandas as pd
import pyfcf
from collections import defaultdict
import project

project.init_figure()

case_studies = ["typhoidsim", "parcels_tutorials", "briefgpt"]
methods = {'aim-nc':'black box', 'aim-rc':'with code', 'aim-lc':'with diff'}
models = ["gpt-4o-mini", "gpt-4o", "o1"]
name_dict = {'typhoidsim': 'Typhoidsim\n(Starsim)', 'parcels_tutorials': 'Tutorials\n(Parcels)', 'briefgpt': 'BriefGPT\n(LangChain)'}
# test_numbers = {'parcels_tutorials': 12, 'typhoidsim': 9, 'briefgpt': 8}
test_numbers = {'parcels_tutorials': 5, 'typhoidsim': 9, 'briefgpt': 8}

# read in the case studies
df = defaultdict(list)

for case_study in case_studies:
    report_files = sc.getfilepaths(
        project.paths.root
        / "case_studies"
        / case_study
        / "assess_tests"
        / "reports"
        / "passing*.json"
    )
    project.logger(f"Found {len(report_files)} report files in {case_study}", "blue")
    for file in report_files:
        passing_data = project.read_json(file)
        fi = file.stem.split("_")  # file info
        method, model, trial = (fi[1], fi[2], fi[3])
        df["case_study"].append(case_study)
        df["method"].append(method)
        df["model"].append(model)
        df["trial"].append(trial)
        if 'passed' not in passing_data['summary']:
            df["passing"].append(0)
            df["passed"].append(0)
        else:
            df["passing"].append(
                passing_data["summary"]["passed"]
                / (passing_data["summary"]["collected"] - passing_data["summary"].get("skipped",0)
            ))
            df["passed"].append(passing_data["summary"]["passed"])

df_passing = pl.DataFrame(df, strict=False)

##################
# Plot max number passing as a heatmap
fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.15))
max_df = df_passing.group_by(["case_study", "model", "method"]).agg(
    pl.max("passed").alias("max_passed")
)
for i, case_study in enumerate(case_studies):
    ax = axes[i]
    group = max_df.filter(pl.col("case_study") == case_study)
    pivot_group = pd.DataFrame(group.to_dict()).pivot(
            index="method", columns="model", values="max_passed"
        )
    pivot_group = pivot_group[models]
    sns.heatmap(
        data=pivot_group.transpose()[list(methods.keys())].rename(columns=methods),
        annot=True,
        annot_kws={"size": 12},
        ax=ax,
        cbar=False,
        vmin=0, vmax=test_numbers[case_study]
    )
    ax.set_title(name_dict[case_study])
    ax.set_ylabel('')
    ax.set_xlabel('')
    if i > 0:
        ax.set_yticklabels('')
    else:
        for tick in ax.get_yticklabels():
            tick.set_rotation(0)
    # rotate x labels 45 deg
    for tick in ax.get_xticklabels():
        tick.set_rotation(45)
plt.tight_layout()
plt.savefig(project.paths.figures / "passed_max_by_study_heatmap.png")

##################
# Plot mean number passing as a heatmap
fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.15))
mean_df = df_passing.group_by(["case_study", "model", "method"]).agg(
    pl.mean("passed").alias("mean_passed")
)
for i, case_study in enumerate(case_studies):
    ax = axes[i]
    group = mean_df.filter(pl.col("case_study") == case_study)
    pivot_group = pd.DataFrame(group.to_dict()).pivot(
            index="method", columns="model", values="mean_passed"
        )
    pivot_group = pivot_group[models]
    sns.heatmap(
        data=pivot_group.transpose()[list(methods.keys())].rename(columns=methods),
        annot=True,
        ax=ax,
    )
    ax.set_title(name_dict[case_study])
    ax.set_ylabel('')
    ax.set_xlabel('')
    if i > 0:
        ax.set_yticklabels('')
    else:
        for tick in ax.get_yticklabels():
            tick.set_rotation(0)
    # rotate x labels 45 deg
    for tick in ax.get_xticklabels():
        tick.set_rotation(45)
plt.tight_layout()
plt.savefig(project.paths.figures / "passed_by_study_heatmap.png")


# ##################
# # Plot pass fraction with model subplots
# fig, axes = plt.subplots(1, 3, figsize=(11, 3))
# for i, model in enumerate(models):
#     ax = axes[i]
#     group = df_passing.filter(pl.col("model") == model)
#     sns.boxplot(
#         data=group, x="method", y="passed", hue="case_study", ax=ax, legend=False
#     )
#     ax.set_xlabel(model)
#     ax.set_ylim(0, 1)
# plt.tight_layout()
# plt.savefig(project.paths.figures / "passing_by_model.png")

# ##################
# # Plot as a heatmap
# fig, axes = plt.subplots(1, 3, figsize=(8.5, 4))
# for i, case_study in enumerate(case_studies):
#     ax = axes[i]
#     group = df_passing.filter(pl.col("case_study") == case_study)
#     sns.boxplot(data=group, x="model", y="passed", hue="method", ax=ax, legend=False)
#     ax.set_title(case_study)
# plt.tight_layout()
# plt.savefig(project.paths.figures / "passing_by_study.png")



# ##################
# # Plot mean as a heatmap
# fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.5))
# mean_df = df_passing.group_by(["case_study", "model", "method"]).agg(
#     pl.mean("passed").alias("mean_passed")
# )
# for i, case_study in enumerate(case_studies):
#     ax = axes[i]
#     group = mean_df.filter(pl.col("case_study") == case_study)
#     pivot_group = pd.DataFrame(group.to_dict()).pivot(
#             index="method", columns="model", values="mean_passed"
#         )
#     pivot_group = pivot_group[models]
#     sns.heatmap(
#         data=pivot_group.transpose(),
#         annot=True,
#         ax=ax,
#     )
#     ax.set_title(name_dict[case_study])
#     ax.set_ylabel('')
#     ax.set_xlabel('')
#     if i > 0:
#         ax.set_yticklabels('')
#     else:
#         for tick in ax.get_yticklabels():
#             tick.set_rotation(0)
#     # rotate x labels 45 deg
#     for tick in ax.get_xticklabels():
#         tick.set_rotation(45)
# plt.tight_layout()
# plt.savefig(project.paths.figures / "passed_by_study_heatmap.png")

# ##################
# # Plot mean as a heatmap
# fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.5))
# mean_df = df_passing.group_by(["case_study", "model", "method"]).agg(
#     pl.mean("passing").alias("mean_passing")
# )
# for i, case_study in enumerate(case_studies):
#     ax = axes[i]
#     group = mean_df.filter(pl.col("case_study") == case_study)
#     pivot_group = pd.DataFrame(group.to_dict()).pivot(
#             index="method", columns="model", values="mean_passing"
#         )*100
#     pivot_group = pivot_group[models]
#     sns.heatmap(
#         data=pivot_group.transpose(),
#         annot=True,
#         ax=ax,
#         vmin=0,
#         vmax=30,
#     )
#     ax.set_title(name_dict[case_study])
#     ax.set_ylabel('')
#     ax.set_xlabel('')
#     if i > 0:
#         ax.set_yticklabels('')
#     else:
#         for tick in ax.get_yticklabels():
#             tick.set_rotation(0)
#     # rotate x labels 45 deg
#     for tick in ax.get_xticklabels():
#         tick.set_rotation(45)
# plt.tight_layout()
# plt.savefig(project.paths.figures / "passing_by_study_heatmap.png")

# ##################
# # Plot max as a heatmap
# fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.5))
# max_df = df_passing.group_by(["case_study", "model", "method"]).agg(
#     pl.max("passing").alias("mean_passing")
# )
# for i, case_study in enumerate(case_studies):
#     ax = axes[i]
#     group = max_df.filter(pl.col("case_study") == case_study)
#     pivot_group = pd.DataFrame(group.to_dict()).pivot(
#             index="method", columns="model", values="mean_passing"
#         )*100
#     pivot_group = pivot_group[models]
#     sns.heatmap(
#         data=pivot_group.transpose(),
#         annot=True,
#         ax=ax,
#         vmin=0,
#         vmax=40,
#     )
#     ax.set_title(name_dict[case_study])
#     ax.set_ylabel('')
#     ax.set_xlabel('')
#     if i > 0:
#         ax.set_yticklabels('')
#     else:
#         for tick in ax.get_yticklabels():
#             tick.set_rotation(0)
#     # rotate x labels 45 deg
#     for tick in ax.get_xticklabels():
#         tick.set_rotation(45)
# plt.tight_layout()
# plt.savefig(project.paths.figures / "passing_max_by_study_heatmap.png")

print("done")
