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

def latex_with_lines(df, *args, **kwargs):
    # https://stackoverflow.com/questions/37417611/pandas-to-latex-how-to-make-lines-in-tables
    kwargs['column_format'] = '|'.join([''] + ['l'] * df.index.nlevels
                                            + ['r'] * df.shape[1] + [''])
    res = df.style.format(precision=2).to_latex(*args, **kwargs)
    return res.replace('\\\\\n', '\\\\ \\hline\n')

project.init_figure()

metrics = ['recall', 'precision']#  'accuracy']
case_studies = ["typhoidsim", "parcels_tutorials", "briefgpt"]
methods = {'aim-nc':'black box', 'aim-rc':'with code', 'aim-lc':'with diff'}
models = ["gpt-4o-mini", "gpt-4o", "o1"]
name_dict = {'typhoidsim': 'Typhoidsim\n(Starsim)', 'parcels_tutorials': 'Tutorials\n(Parcels)', 'briefgpt': 'BriefGPT\n(LangChain)'}

# load datasets
df = None
for case_study in case_studies:
    df_ = pl.read_csv(project.paths.root / "case_studies" / case_study / "assess_lines" / "data" / 'changed_lines.csv')
    df_ = df_.with_columns(pl.lit(case_study).alias('case_study'))
    if df is None:
        df = df_
    else:
        df = pl.concat((df, df_))
    print(len(df))

# fig, axes = plt.subplots(len(models), len(metrics), figsize=(11, 8))
# for iy, case_study in enumerate(case_studies):
#     for ix, metric in enumerate(metrics):
#         group = df.filter(pl.col('case_study') == case_study)
#         group = group.sort('model')
#         ax = axes[iy, ix]
#         sns.stripplot(
#             data=group, x='model', y=metric, hue='method',
#             dodge=True, alpha=.2, legend=True, ax=ax,  hue_order=methods.keys()
#         )
#         sns.pointplot(
#             data=group, x="model", y=metric, hue="method",
#             dodge=.4, linestyle="none", errorbar=None,
#             marker="_", markersize=20, markeredgewidth=3,
#             ax=ax, legend=False,  hue_order=methods.keys()
#         )        
#         if iy == 0:
#             ax.set_title(metric)
#         if ix == 0:
#             ax.text(0, 1, case_study, transform=ax.transAxes, verticalalignment='top', horizontalalignment='left')
# fig.tight_layout()
# plt.savefig(project.paths.figures / 'line_assessment_all.png')

fig, axes = plt.subplots(1, len(metrics), figsize=(8.5, 3.25))
for ix, metric in enumerate(metrics):
    group = df.filter((pl.col('model') == 'gpt-4o'))
    group = group.with_columns(pl.struct(['method']).map_elements(lambda x: methods[x['method']], return_dtype=pl.Utf8).alias('method'))
    group = group.with_columns(pl.struct('case_study').map_elements(lambda x: name_dict[x['case_study']], return_dtype=pl.Utf8).alias('case_study'))
    ax = axes[ix]
    sns.stripplot(
        data=group, x='case_study', y=metric, hue='method',
        dodge=True, alpha=.2, legend=False, ax=ax,  hue_order=methods.values()
    )
    sns.pointplot(
        data=group, x="case_study", y=metric, hue="method",
        dodge=.4, linestyle="none", errorbar=None,
        marker="_", markersize=20, markeredgewidth=3,
        ax=ax, legend=True if ix == 2 else False,  hue_order=methods.values()
    )   
    if ix == 2:
        sns.move_legend(ax,'upper right', frameon=False)         
    ax.set_title(metric.capitalize(), fontdict={'weight':'bold'})
    ax.set_ylim(0, None)
    ax.set_ylabel('')
    ax.set_xlabel('')
    sc.boxoff(ax)
fig.tight_layout()
plt.savefig(project.paths.figures / 'line_assessment.png')

# create a pivot_table of the results
df_pivot = df.group_by(['case_study', 'model', 'method']).agg(pl.mean('accuracy').alias('accuracy'), pl.mean('precision').alias('precision'), pl.mean('recall').alias('recall')) 
df_pivot = pd.DataFrame(df_pivot.to_dict()).pivot_table(index=['case_study', 'model'], columns='method', values=['accuracy', 'precision', 'recall'])
with open(project.paths.root / 'playpen' / 'metrics_table.tex', 'w') as f:
    f.write(latex_with_lines(df_pivot))
print("done")


# fig, axes = plt.subplots(len(models), len(metrics), figsize=(11, 8))
# for iy, model in enumerate(models):
#     for ix, metric in enumerate(metrics):
#         group = df.filter(pl.col('model') == model)
#         ax = axes[iy, ix]
#         sns.stripplot(
#             data=group, x='case_study', y=metric, hue='method',
#             dodge=True, alpha=.2, legend=True, ax=ax, hue_order=methods.keys()
#         )
#         sns.pointplot(
#             data=group, x="case_study", y=metric, hue="method",
#             dodge=.4, linestyle="none", errorbar=None,
#             marker="_", markersize=20, markeredgewidth=3,
#             ax=ax, legend=False,  hue_order=methods.keys()
#         )        
#         if iy == 0:
#             ax.set_title(metric)
#         if ix == 0:
#             ax.text(0, 1, model, transform=ax.transAxes, verticalalignment='top', horizontalalignment='left')
# fig.tight_layout()
# plt.savefig(project.paths.figures / 'line_assessment1.png')